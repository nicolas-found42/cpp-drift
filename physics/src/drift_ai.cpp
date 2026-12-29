#include "drift/drift_ai.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace drift {

namespace {

constexpr float kAxisMax = 32767.0f;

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

// Precomputed relative obstacle record shared across all 21 lidar rays per observation.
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

PrecompRayObs make_precomp_ray_obs(const OBB& b, Vec2 origin) noexcept {
    PrecompRayObs dst{};
    dst.to_x = b.center.x - origin.x;
    dst.to_y = b.center.y - origin.y;
    dst.r = b.half.x + b.half.y;
    dst.hx = b.half.x;
    dst.hy = b.half.y;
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

// Minimum distance along ray (origin + t*dir, t >= 0) to any wall or obstacle in the active floor
// (or the active ramp chute walls when currently driving on a vertical connecting ramp).
// Uses precomputed wall distances and relative obstacle geometry shared across all 21 rays,
// falling through to the full Garage lists when a custom garage exceeds the stack buffers.
double raycast_surface_fast(const Garage& g, const Ramp* active_ramp, Vec2 origin, Vec2 dir,
                            const double* wall_sd, std::size_t n_walls,
                            const PrecompRayObs* obs_buf, std::size_t n_obs,
                            std::size_t obs_overflow_start,
                            double max_dist = 90.0) noexcept {
    double best = max_dist;
    if (active_ramp != nullptr) {
        const std::array<Wall, 4> chute_walls{{
            {{1.0, 0.0}, active_ramp->min_x},
            {{-1.0, 0.0}, -active_ramp->max_x},
            {{0.0, 1.0}, -kTowerHalfY},
            {{0.0, -1.0}, -kTowerHalfY},
        }};
        for (const Wall& w : chute_walls) {
            const double signed_dist = dot(w.normal, origin) - w.offset;
            if (signed_dist <= 0.0) return 0.0;
            const double denom = dot(w.normal, dir);
            if (denom < -1e-9) {
                const double t = signed_dist / (-denom);
                if (t < best) best = t;
            }
        }
        return best;
    }
    for (std::size_t wi = 0; wi < n_walls; ++wi) {
        const double signed_dist = wall_sd[wi];
        if (signed_dist <= 0.0) return 0.0;
        const double denom = dot(g.walls[wi].normal, dir);
        if (denom < -1e-9) {
            const double t = signed_dist / (-denom);
            if (t < best) best = t;
        }
    }
    for (std::size_t wi = n_walls; wi < g.walls.size(); ++wi) {
        const double signed_dist = dot(g.walls[wi].normal, origin) - g.walls[wi].offset;
        if (signed_dist <= 0.0) return 0.0;
        const double denom = dot(g.walls[wi].normal, dir);
        if (denom < -1e-9) {
            const double t = signed_dist / (-denom);
            if (t < best) best = t;
        }
    }
    for (std::size_t i = 0; i < n_obs; ++i) {
        const PrecompRayObs& o = obs_buf[i];
        const double proj = o.to_x * dir.x + o.to_y * dir.y;
        if (proj < -o.r || proj - o.r > best) continue;
        const double perp_d = std::abs(o.to_x * dir.y - o.to_y * dir.x);
        if (perp_d > o.r) continue;
        const double t = ray_precomp_obb(dir, o);
        if (t < best) best = t;
    }
    for (std::size_t oi = obs_overflow_start; oi < g.obstacles.size(); ++oi) {
        const OBB& b = g.obstacles[oi].box;
        const double to_x = b.center.x - origin.x;
        const double to_y = b.center.y - origin.y;
        const double r = b.half.x + b.half.y;
        if (std::abs(to_x) > best + r || std::abs(to_y) > best + r) continue;
        const double proj = to_x * dir.x + to_y * dir.y;
        if (proj < -r || proj - r > best) continue;
        const double perp_d = std::abs(to_x * dir.y - to_y * dir.x);
        if (perp_d > r) continue;
        const double t = ray_precomp_obb(dir, make_precomp_ray_obs(b, origin));
        if (t < best) best = t;
    }
    return best;
}

double point_box_dist(Vec2 p, const OBB& b) noexcept {
    const Vec2 d = p - b.center;
    const Vec2 local = (b.angle == 0.0) ? d : rotate(d, -b.angle);
    const double dx = std::max(std::abs(local.x) - b.half.x, 0.0);
    const double dy = std::max(std::abs(local.y) - b.half.y, 0.0);
    return std::sqrt(dx * dx + dy * dy);
}

double obb_obb_gap(const OBB& a, const OBB& b) noexcept {
    if (collide_obb_obb(a, b).hit) return 0.0;
    double best = std::numeric_limits<double>::infinity();
    for (const Vec2& c : a.corners()) best = std::min(best, point_box_dist(c, b));
    for (const Vec2& c : b.corners()) best = std::min(best, point_box_dist(c, a));
    return best;
}

// Precomputed 16 unit directions every 22.5 degrees in body frame.
struct BodyRayTable {
    std::array<double, 16> cx{};
    std::array<double, 16> sy{};

    BodyRayTable() noexcept {
        for (std::size_t i = 0; i < 16; ++i) {
            const double a = kTau * static_cast<double>(i) / 16.0;
            cx[i] = std::cos(a);
            sy[i] = std::sin(a);
        }
    }
};

const BodyRayTable& body_rays() noexcept {
    static const BodyRayTable kTable{};
    return kTable;
}

struct RampTargetChoice {
    int ramp_index{-1};
    bool ascending{true};
    bool target_unvisited{false};
};

// Selects the next ramp target for multi-floor tower progression. Prefers climbing toward
// unvisited upper stories until the Roof Deck is reached, then descending cleanly through all
// unvisited lower stories so runs starting at any story traverse the full 7-story tower.
RampTargetChoice choose_tower_ramp(const Simulation& sim) noexcept {
    const ParkingTower* tower = sim.tower();
    if (tower == nullptr) return {};
    const CarState& s = sim.state();
    const DriftScore& sc = sim.score();
    const std::uint8_t mask = sc.visited_floors_mask;
    auto is_unvisited = [&](int fl) noexcept {
        return fl >= 0 && fl < ParkingTower::kFloorCount &&
               (mask & static_cast<std::uint8_t>(1u << static_cast<unsigned>(fl))) == 0u &&
               sc.floor_cooldown[static_cast<std::size_t>(fl)] <= 0.0;
    };

    if (s.ramp_index >= 0 && s.ramp_index < static_cast<int>(tower->ramps.size())) {
        const Ramp& r = tower->ramps[static_cast<std::size_t>(s.ramp_index)];
        const bool asc = (s.floor_index == r.lower_floor);
        const int dest = asc ? r.upper_floor : r.lower_floor;
        return {s.ramp_index, asc, is_unvisited(dest)};
    }
    const int up_r = tower->up_ramp_for_floor(s.floor_index);
    const int dn_r = tower->down_ramp_for_floor(s.floor_index);
    bool unvisited_above = false;
    for (int f = s.floor_index + 1; f < ParkingTower::kFloorCount; ++f) {
        if (is_unvisited(f)) {
            unvisited_above = true;
            break;
        }
    }
    bool unvisited_below = false;
    for (int f = 0; f < s.floor_index; ++f) {
        if (is_unvisited(f)) {
            unvisited_below = true;
            break;
        }
    }
    if (up_r >= 0 && unvisited_above) return {up_r, true, is_unvisited(s.floor_index + 1)};
    if (dn_r >= 0 && unvisited_below) return {dn_r, false, is_unvisited(s.floor_index - 1)};
    if (dn_r >= 0) return {dn_r, false, false};
    if (up_r >= 0) return {up_r, true, false};
    return {};
}

}  // namespace

void mirror_observation(std::span<float, kAiObsDim> o) noexcept {
    // Exact odd-parity channels under left-right body-frame reflection:
    //  1: v_lat, 3: sin(beta), 6: yaw_rate, 7: steer_angle, 14: accel_lat, 22: prev_stick_x,
    // 47: pillar0_by, 51: pillar1_by, 56: same_dir_turn_rad, 62: esc_by, 64: ramp_by,
    // 70: front_minus_rear_slip_angle, 71: sat_nm, 72: rear_lat_load_diff, 73: accel_lat_rate,
    // 76: road_roll, 77: sin(ramp_heading_delta).
    constexpr std::array<std::size_t, 17> kFlipIdx{1,  3,  6,  7,  14, 22, 47, 51, 56,
                                                   62, 64, 70, 71, 72, 73, 76, 77};
    for (std::size_t idx : kFlipIdx) o[idx] = -o[idx];
    for (std::size_t i = 1; i < 8; ++i) std::swap(o[25 + i], o[25 + (16 - i)]);
    std::swap(o[41], o[45]);
    std::swap(o[42], o[44]);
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

void extract_observation(const Simulation& sim, const ControllerInput& prev_pad,
                         std::span<float, kAiObsDim> out) noexcept {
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

    const double rear_omega = 0.5 * (s.wheel_omega[RL] + s.wheel_omega[RR]);
    const double rear_v = rear_omega * vp.wheel_radius;
    const double front_util = 0.5 * (s.utilization[FL] + s.utilization[FR]);
    const double rear_util = 0.5 * (s.utilization[RL] + s.utilization[RR]);
    const double front_comb = 0.5 * (s.combined_slip[FL] + s.combined_slip[FR]);
    const double rear_comb = 0.5 * (s.combined_slip[RL] + s.combined_slip[RR]);
    const double front_sa = 0.5 * (s.slip_angle[FL] + s.slip_angle[FR]);
    const double rear_sa = 0.5 * (s.slip_angle[RL] + s.slip_angle[RR]);

    // [0..16] Car kinematics & drivetrain.
    out[0] = safe_clamp(v_long / 25.0, -2.0, 2.0);
    out[1] = safe_clamp(v_lat / 25.0, -2.0, 2.0);
    out[2] = safe_clamp(speed / 25.0, 0.0, 2.0);
    out[3] = safe_clamp(std::sin(beta), -1.0, 1.0);
    out[4] = safe_clamp(std::cos(beta), -1.0, 1.0);
    out[5] = safe_clamp(beta_deg / 115.0, 0.0, 1.5);
    out[6] = safe_clamp(s.yaw_rate / 4.0, -2.0, 2.0);
    out[7] = safe_clamp(s.steer_angle / std::max(vp.max_steer, 1e-3), -1.0, 1.0);
    out[8] = safe_clamp(rear_v / 35.0, -1.0, 2.0);
    out[9] = safe_clamp((s.engine_rpm - 4500.0) / 4000.0, -1.5, 1.5);
    out[10] = safe_clamp(s.boost, 0.0, 1.0);
    out[11] = safe_clamp(static_cast<double>(s.gear) / 5.0, -0.2, 1.0);
    out[12] = s.shift_timer > 0.0 ? 1.0f : 0.0f;
    out[13] = safe_clamp(s.accel_long / 15.0, -2.0, 2.0);
    out[14] = safe_clamp(s.accel_lat / 15.0, -2.0, 2.0);
    out[15] = safe_clamp(rear_util, 0.0, 1.5);
    out[16] = safe_clamp(rear_comb / 3.0, 0.0, 2.0);

    // [17..21] Drift score HUD state.
    out[17] = sc.drifting ? 1.0f : 0.0f;
    out[18] = sc.near_pillar ? 1.0f : 0.0f;
    out[19] = sc.scraping ? 1.0f : 0.0f;
    out[20] = safe_clamp(sc.multiplier / 5.0, 0.0, 1.6);
    out[21] = safe_clamp(sc.idle_time / 1.2, 0.0, 1.0);

    // [22..24] Previous gamepad axes.
    out[22] = safe_clamp(static_cast<double>(prev_pad.left_stick_x) / kAxisMax, -1.0, 1.0);
    out[23] = safe_clamp(static_cast<double>(prev_pad.right_trigger) / kAxisMax, 0.0, 1.0);
    out[24] = safe_clamp(static_cast<double>(prev_pad.left_trigger) / kAxisMax, 0.0, 1.0);

    // [25..40] 16 body-frame 360-degree bumper-clearance lidar rays (ramp-aware, 90 m range).
    const Vec2 pos = is_finite(s.pos) ? s.pos : Vec2{};
    const Vec2 origin{pos.x + cy * vp.box_center_x, pos.y + sy * vp.box_center_x};
    const OBB car_obb{origin, {vp.half_length, vp.half_width}, yaw};
    const ParkingTower* tower = sim.tower();
    const Ramp* active_ramp =
        (tower != nullptr && s.ramp_index >= 0 &&
         s.ramp_index < static_cast<int>(tower->ramps.size()))
            ? &tower->ramps[static_cast<std::size_t>(s.ramp_index)]
            : nullptr;

    // Precompute wall signed distances & relative obstacle data ONCE for all 21 lidar rays.
    // Built-in floors stay well inside the stack caches; custom garages exceeding them fall
    // through cleanly in raycast_surface_fast with zero truncation or heap allocation.
    std::array<double, 16> wall_sd_buf{};
    std::array<PrecompRayObs, 128> obs_buf{};
    const std::size_t n_walls = std::min(g.walls.size(), wall_sd_buf.size());
    std::size_t n_obs = 0;
    std::size_t obs_overflow_start = g.obstacles.size();
    if (active_ramp == nullptr) {
        for (std::size_t wi = 0; wi < n_walls; ++wi) {
            wall_sd_buf[wi] = dot(g.walls[wi].normal, origin) - g.walls[wi].offset;
        }
        for (std::size_t oi = 0; oi < g.obstacles.size(); ++oi) {
            const OBB& b = g.obstacles[oi].box;
            const double to_x = b.center.x - origin.x;
            const double to_y = b.center.y - origin.y;
            const double r = b.half.x + b.half.y;
            if (std::abs(to_x) > 90.0 + r || std::abs(to_y) > 90.0 + r) continue;
            if (n_obs == obs_buf.size()) {
                obs_overflow_start = oi;
                break;
            }
            obs_buf[n_obs++] = make_precomp_ray_obs(b, origin);
        }
    }

    const BodyRayTable& table = body_rays();
    for (std::size_t i = 0; i < 16; ++i) {
        const Vec2 dir{cy * table.cx[i] - sy * table.sy[i], sy * table.cx[i] + cy * table.sy[i]};
        const double raw_d = raycast_surface_fast(g, active_ramp, origin, dir, wall_sd_buf.data(),
                                                  n_walls, obs_buf.data(), n_obs,
                                                  obs_overflow_start, 90.0);
        const double rx = (std::abs(table.cx[i]) > 1e-6) ? (vp.half_length / std::abs(table.cx[i]))
                                                         : 1e6;
        const double ry = (std::abs(table.sy[i]) > 1e-6) ? (vp.half_width / std::abs(table.sy[i]))
                                                         : 1e6;
        const double car_extent = std::min(rx, ry);
        const double clearance = std::max(0.0, raw_d - car_extent);
        out[25 + i] = static_cast<float>(1.0 / (1.0 + clearance / 6.0));
    }

    // [41..45] 5 velocity-aligned forward rays (-30, -15, 0, +15, +30 deg around travel vector).
    const Vec2 vel_unit = (speed > 0.5) ? Vec2{vx_w / speed, vy_w / speed} : Vec2{cy, sy};
    // Exact precomputed cos/sin(-30, -15, 0, +15, +30 deg) avoid 11 trig calls per observation.
    constexpr std::array<double, 5> kVelCos{0.86602540378443865, 0.96592582628906831, 1.0,
                                            0.96592582628906831, 0.86602540378443865};
    constexpr std::array<double, 5> kVelSin{-0.5, -0.25881904510252074, 0.0,
                                            0.25881904510252074, 0.5};
    for (std::size_t i = 0; i < 5; ++i) {
        const Vec2 dir{vel_unit.x * kVelCos[i] - vel_unit.y * kVelSin[i],
                       vel_unit.y * kVelCos[i] + vel_unit.x * kVelSin[i]};
        const double raw_d = raycast_surface_fast(g, active_ramp, origin, dir, wall_sd_buf.data(),
                                                  n_walls, obs_buf.data(), n_obs,
                                                  obs_overflow_start, 90.0);
        const double lcx = cy * dir.x + sy * dir.y;
        const double lsy = -sy * dir.x + cy * dir.y;
        const double rx = (std::abs(lcx) > 1e-6) ? (vp.half_length / std::abs(lcx)) : 1e6;
        const double ry = (std::abs(lsy) > 1e-6) ? (vp.half_width / std::abs(lsy)) : 1e6;
        const double clearance = std::max(0.0, raw_d - std::min(rx, ry));
        out[41 + i] = static_cast<float>(1.0 / (1.0 + clearance / 9.0));
    }

    // [46..53] Nearest 2 FRESH pillars in car body frame (exact OBB gap for 1.5 m PILLAR CLIP).
    // Match garage.cpp's floor-namespaced pillar ID (floor_index * 1024 + idx) so stale-pillar
    // skipping works identically on every story B2F..RF (fixes D2).
    auto pillar_orbitable = [&](const Obstacle& pillar) noexcept -> bool {
        for (const Wall& w : g.walls) {
            if (dot(w.normal, pillar.box.center) - w.offset < 4.5) return false;
        }
        for (const Obstacle& b : g.obstacles) {
            if (b.kind != ObstacleKind::Barrier) continue;
            if (length(b.box.center - pillar.box.center) < b.box.bounding_radius() + 3.5) {
                return false;
            }
        }
        return true;
    };

    const int stale_pillar_id = (sc.same_pillar_time > 1.2) ? sc.last_pillar_id : -1;
    int best_idx[2] = {-1, -1};
    double best_d2[2] = {std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::infinity()};
    if (active_ramp == nullptr) {
        for (int pass = 0; pass < 3 && best_idx[0] < 0; ++pass) {
            for (std::size_t i = 0; i < g.obstacles.size(); ++i) {
                const Obstacle& o = g.obstacles[i];
                if (o.kind != ObstacleKind::Pillar) continue;
                const int pid = g.floor_index * 1024 + static_cast<int>(i);
                if (pass < 2 && pid == stale_pillar_id) continue;
                const Vec2 diff = o.box.center - origin;
                const double d2 = diff.x * diff.x + diff.y * diff.y;
                // Skip expensive wall/barrier clearance test when farther than current 2nd nearest!
                if (d2 >= best_d2[1]) continue;
                if (pass == 0 && !pillar_orbitable(o)) continue;
                if (d2 < best_d2[0]) {
                    best_d2[1] = best_d2[0];
                    best_idx[1] = best_idx[0];
                    best_d2[0] = d2;
                    best_idx[0] = static_cast<int>(i);
                } else {
                    best_d2[1] = d2;
                    best_idx[1] = static_cast<int>(i);
                }
            }
        }
    }

    for (int k = 0; k < 2; ++k) {
        const std::size_t base = 46 + static_cast<std::size_t>(k) * 4;
        if (best_idx[k] < 0) {
            out[base + 0] = 0.0f;
            out[base + 1] = 0.0f;
            out[base + 2] = 0.0f;
            out[base + 3] = 0.0f;
            continue;
        }
        const Obstacle& p = g.obstacles[static_cast<std::size_t>(best_idx[k])];
        const Vec2 diff = p.box.center - origin;
        const double dist = std::sqrt(best_d2[k]);
        const double bx = cy * diff.x + sy * diff.y;
        const double by = -sy * diff.x + cy * diff.y;
        const double gap = obb_obb_gap(car_obb, p.box);
        const double inv_d = (dist > 1e-6) ? (1.0 / dist) : 0.0;
        const double approach_dot = (diff.x * vel_unit.x + diff.y * vel_unit.y) * inv_d;

        out[base + 0] = safe_clamp(bx / (dist + 2.0), -1.0, 1.0);
        out[base + 1] = safe_clamp(by / (dist + 2.0), -1.0, 1.0);
        out[base + 2] = static_cast<float>(1.0 / (1.0 + gap / 2.0));
        out[base + 3] = safe_clamp(approach_dot, -1.0, 1.0);
    }

    // [54..55] Smooth multiplier-ramp progress & transmission mode.
    out[54] = safe_clamp(sc.drift_time / 22.0, 0.0, 1.2);
    out[55] = s.manual ? 1.0f : 0.0f;

    // [56..60] Anti-circle / freshness signals (signed revolution budget, heat, penalty, banner).
    out[56] = safe_clamp(sc.same_dir_turn_rad / (1.5 * kPi), -1.5, 1.5);
    out[57] = safe_clamp(sc.stale_heat, 0.0, 1.0);
    out[58] = safe_clamp(sc.circle_penalty_rate, 0.0, 1.0);
    out[59] = sc.circling ? 1.0f : 0.0f;
    out[60] = safe_clamp(sc.same_pillar_time / 2.5, 0.0, 1.5);

    // [61..62] Body-frame vector pointing away from recent spatial trail centroid (toward fresh ground).
    double esc_bx = 0.0;
    double esc_by = 0.0;
    if (sc.trail_count > 0) {
        Vec2 centroid{};
        int same_fl = 0;
        for (std::size_t age = 0; age < sc.trail_count; ++age) {
            const std::size_t idx =
                (static_cast<std::size_t>(sc.trail_head) + DriftScore::kTrailSize - 1u - age) %
                DriftScore::kTrailSize;
            if (sc.trail_floor[idx] == static_cast<std::int8_t>(s.floor_index)) {
                centroid += sc.trail_pos[idx];
                ++same_fl;
            }
        }
        if (same_fl > 0) {
            const Vec2 away = pos - (centroid / static_cast<double>(same_fl));
            const double ad = length(away);
            if (ad > 0.5) {
                const double bx = cy * away.x + sy * away.y;
                const double by = -sy * away.x + cy * away.y;
                esc_bx = bx / (ad + 5.0);
                esc_by = by / (ad + 5.0);
            }
        }
    }
    out[61] = safe_clamp(esc_bx, -1.0, 1.0);
    out[62] = safe_clamp(esc_by, -1.0, 1.0);

    // [63..67] Vertical ramp portal guidance & current ramp/grade state.
    double ramp_bx = 0.0;
    double ramp_by = 0.0;
    double ramp_prox = 0.0;
    double ramp_sin_psi = 0.0;
    double ramp_cos_psi = 1.0;
    bool ramp_unvisited = false;

    const RampTargetChoice choice = choose_tower_ramp(sim);
    ramp_unvisited = choice.target_unvisited;

    if (active_ramp != nullptr) {
        const bool asc = (s.floor_index == active_ramp->lower_floor);
        const double target_y = asc ? active_ramp->high_y : active_ramp->low_y;
        const Vec2 target{0.5 * (active_ramp->min_x + active_ramp->max_x), target_y};
        const Vec2 diff = target - origin;
        const double dist = length(diff);
        ramp_bx = (cy * diff.x + sy * diff.y) / (dist + 2.0);
        ramp_by = (-sy * diff.x + cy * diff.y) / (dist + 2.0);
        ramp_prox = 1.0 / (1.0 + dist / 25.0);

        const double chute_dir_y = asc ? (active_ramp->high_y > active_ramp->low_y ? 1.0 : -1.0)
                                       : (active_ramp->low_y > active_ramp->high_y ? 1.0 : -1.0);
        const double chute_yaw = (chute_dir_y > 0.0) ? (0.5 * kPi) : (-0.5 * kPi);
        const double dpsi = wrap_angle(chute_yaw - yaw);
        ramp_sin_psi = std::sin(dpsi);
        ramp_cos_psi = std::cos(dpsi);
    } else if (tower != nullptr && choice.ramp_index >= 0) {
        const Ramp& r = tower->ramps[static_cast<std::size_t>(choice.ramp_index)];
        const bool ascending = choice.ascending;
        const double portal_y = ascending ? r.low_y : r.high_y;
        const double ramp_dir = (r.high_y > r.low_y) ? 1.0 : -1.0;
        const double entry_dir = ascending ? ramp_dir : -ramp_dir;
        const double approach_sign = -entry_dir;
        const bool behind_bulkhead =
            (r.on_east ? (origin.x > 65.0) : (origin.x < -65.0)) &&
            (origin.y - portal_y) * approach_sign < 0.0;
        const bool aligned_for_mouth =
            (origin.y - portal_y) * approach_sign >= 4.0 &&
            (r.on_east ? (origin.x > 46.0) : (origin.x < -46.0));
        Vec2 target{};
        if (behind_bulkhead) {
            target = {r.on_east ? 42.0 : -42.0, origin.y};
        } else if (aligned_for_mouth) {
            target = {0.5 * (r.min_x + r.max_x), portal_y};
        } else {
            target = {r.on_east ? 62.0 : -62.0, portal_y + approach_sign * 18.0};
        }
        const Vec2 diff = target - origin;
        const double dist = length(diff);
        ramp_bx = (cy * diff.x + sy * diff.y) / (dist + 4.0);
        ramp_by = (-sy * diff.x + cy * diff.y) / (dist + 4.0);
        ramp_prox = 1.0 / (1.0 + dist / 25.0);

        const double chute_yaw = (entry_dir > 0.0) ? (0.5 * kPi) : (-0.5 * kPi);
        const double dpsi = wrap_angle(chute_yaw - yaw);
        ramp_sin_psi = std::sin(dpsi);
        ramp_cos_psi = std::cos(dpsi);
    }
    out[63] = safe_clamp(ramp_bx, -1.0, 1.0);
    out[64] = safe_clamp(ramp_by, -1.0, 1.0);
    out[65] = safe_clamp(ramp_prox, 0.0, 1.0);
    out[66] = (active_ramp != nullptr) ? 1.0f : 0.0f;
    out[67] = safe_clamp(s.road_pitch / 0.25, -1.0, 1.0);

    // [68..79] Vehicle-dynamics & ramp-chute alignment telemetry cues (already computed in CarState).
    out[68] = safe_clamp(front_util, 0.0, 1.5);
    out[69] = safe_clamp(front_comb / 3.0, 0.0, 2.0);
    out[70] = safe_clamp((front_sa - rear_sa) / 0.8, -1.5, 1.5);
    out[71] = safe_clamp(s.sat_nm / 60.0, -2.0, 2.0);
    const double rear_load_sum = std::max(s.load[RL] + s.load[RR], 100.0);
    out[72] = safe_clamp((s.load[RR] - s.load[RL]) / rear_load_sum, -1.0, 1.0);
    out[73] = safe_clamp(s.accel_lat_rate / 40.0, -2.0, 2.0);
    out[74] = prev_pad.button_a ? 1.0f : 0.0f;
    out[75] = prev_pad.button_x ? 1.0f : 0.0f;
    out[76] = safe_clamp(s.road_roll / 0.25, -1.0, 1.0);
    out[77] = safe_clamp(ramp_sin_psi, -1.0, 1.0);
    out[78] = safe_clamp(ramp_cos_psi, -1.0, 1.0);
    out[79] = ramp_unvisited ? 1.0f : 0.0f;
}

void evaluate_policy(const PolicyWeights& weights, std::span<const float, kAiObsDim> obs,
                     std::span<float, kAiActDim> out) noexcept {
    const float* p = weights.data.data();
    const float* w1 = p;
    p += kAiW1Size;
    const float* b1 = p;
    p += kAiB1Size;
    const float* w2 = p;
    p += kAiW2Size;
    const float* b2 = p;
    p += kAiB2Size;
    const float* w3 = p;
    p += kAiW3Size;
    const float* b3 = p;

    std::array<float, kAiHidden1> h1{};
    for (std::size_t i = 0; i < kAiHidden1; ++i) {
        const float* row = w1 + i * kAiObsDim;
        float acc = b1[i];
        for (std::size_t j = 0; j < kAiObsDim; ++j) {
            acc += row[j] * obs[j];
        }
        h1[i] = std::tanh(acc);
    }

    std::array<float, kAiHidden2> h2{};
    for (std::size_t i = 0; i < kAiHidden2; ++i) {
        const float* row = w2 + i * kAiHidden1;
        float acc = b2[i];
        for (std::size_t j = 0; j < kAiHidden1; ++j) {
            acc += row[j] * h1[j];
        }
        h2[i] = std::tanh(acc);
    }

    for (std::size_t i = 0; i < kAiActDim; ++i) {
        const float* row = w3 + i * kAiHidden2;
        float acc = b3[i];
        for (std::size_t j = 0; j < kAiHidden2; ++j) {
            acc += row[j] * h2[j];
        }
        out[i] = std::isfinite(acc) ? acc : 0.0f;
    }
}

ControllerInput decode_controller_action(std::span<const float, kAiActDim> logits,
                                         int& shift_cooldown) noexcept {
    ControllerInput pad{};
    pad.left_stick_x = quantize_signed_axis(std::tanh(logits[0]));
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
    return pad;
}

ControllerInput DriftAiDriver::sample_controller(const Simulation& sim) noexcept {
    std::array<float, kAiObsDim> obs{};
    std::array<float, kAiActDim> logits{};
    extract_observation(sim, last_pad_, obs);
    evaluate_policy(*weights_, obs, logits);
    last_pad_ = decode_controller_action(logits, shift_cooldown_);
    return last_pad_;
}

ControlInput DriftAiDriver::next_control(const Simulation& sim) noexcept {
    if (substep_ == 0) {
        const ControllerInput pad = sample_controller(sim);
        held_control_ = adapter_.to_control_input(pad);
        ControlInput first = held_control_;
        held_control_.shift = 0;  // edge-triggered shift applies only on substep 0
        substep_ = (kAiControlSubsteps > 1) ? 1 : 0;
        return first;
    }
    ++substep_;
    if (substep_ >= kAiControlSubsteps) substep_ = 0;
    return held_control_;
}

AiEvalMetrics evaluate_policy_headless(const PolicyWeights& weights, const Garage& garage,
                                       double duration_s, const VehicleParams& params) noexcept {
    Simulation sim(params, garage);
    DriftAiDriver driver(weights);
    AiEvalMetrics m{};

    const int total_ticks =
        std::max(1, static_cast<int>(std::llround(std::max(duration_s, 0.0) * Simulation::kHz)));
    int drift_ticks = 0;
    int clip_ticks = 0;
    int circle_ticks = 0;
    int scrape_ticks = 0;
    double speed_sum = 0.0;
    double drift_beta_sum = 0.0;
    double prev_steer = 0.0;
    double steer_sq_sum = 0.0;
    int steer_samples = 0;
    double min_x = sim.state().pos.x, max_x = sim.state().pos.x;
    double min_y = sim.state().pos.y, max_y = sim.state().pos.y;
    std::uint32_t floor_mask = 1u << static_cast<unsigned>(std::clamp(sim.state().floor_index, 0, 15));
    int prev_floor = sim.state().floor_index;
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
            const double cur_steer =
                static_cast<double>(driver.last_controller().left_stick_x) / kAxisMax;
            if (steer_samples > 0) {
                const double ds = cur_steer - prev_steer;
                steer_sq_sum += ds * ds;
            }
            prev_steer = cur_steer;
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
        if (sc.scraping) ++scrape_ticks;
        if (sc.combo_lost_to_impact) {
            ++m.impacts;
        } else if (prev_combo == 0.0 && sim.last_impact_impulse() > 0.0 &&
                   sim.last_impact_impulse() > params.mass * sim.garage().combo_crash_speed * 0.5) {
            ++m.impacts;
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
    m.scrape_fraction = static_cast<double>(scrape_ticks) / static_cast<double>(total_ticks);
    m.mean_speed_ms = speed_sum / static_cast<double>(total_ticks);
    m.mean_beta_deg = (drift_ticks > 0) ? (drift_beta_sum / static_cast<double>(drift_ticks)) : 0.0;
    m.steer_rms_dt = (steer_samples > 1)
                         ? std::sqrt(steer_sq_sum / static_cast<double>(steer_samples - 1))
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
