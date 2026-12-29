#include "drift/drift_ai.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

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

// Fast exact ray intersection distance against one OBB (returns +inf on miss).
double ray_obb_distance(Vec2 origin, Vec2 dir, const OBB& box) noexcept {
    Vec2 ro = origin - box.center;
    Vec2 rd = dir;
    if (box.angle != 0.0) {
        const double c = std::cos(box.angle);
        const double s = std::sin(box.angle);
        ro = {c * ro.x + s * ro.y, -s * ro.x + c * ro.y};
        rd = {c * rd.x + s * rd.y, -s * rd.x + c * rd.y};
    }

    double tmin = -std::numeric_limits<double>::infinity();
    double tmax = std::numeric_limits<double>::infinity();

    auto slab = [&](double o, double d, double h) noexcept -> bool {
        if (std::abs(d) < 1e-12) {
            return std::abs(o) <= h;
        }
        const double inv = 1.0 / d;
        double t1 = (-h - o) * inv;
        double t2 = (h - o) * inv;
        if (t1 > t2) std::swap(t1, t2);
        tmin = std::max(tmin, t1);
        tmax = std::min(tmax, t2);
        return tmax >= tmin;
    };

    if (!slab(ro.x, rd.x, box.half.x)) return std::numeric_limits<double>::infinity();
    if (!slab(ro.y, rd.y, box.half.y)) return std::numeric_limits<double>::infinity();
    if (tmax < 0.0) return std::numeric_limits<double>::infinity();
    return std::max(tmin, 0.0);
}

// Minimum distance along ray (origin + t*dir, t >= 0) to any wall or obstacle in the garage.
double raycast_garage(const Garage& g, Vec2 origin, Vec2 dir, double max_dist = 60.0) noexcept {
    double best = max_dist;
    for (const Wall& w : g.walls) {
        const double signed_dist = dot(w.normal, origin) - w.offset;
        if (signed_dist <= 0.0) return 0.0;
        const double denom = dot(w.normal, dir);
        if (denom < -1e-9) {
            const double t = signed_dist / (-denom);
            if (t < best) best = t;
        }
    }
    for (const Obstacle& o : g.obstacles) {
        const Vec2 to_box = o.box.center - origin;
        const double r = o.box.half.x + o.box.half.y;
        const double proj = dot(to_box, dir);
        if (proj < -r || proj - r > best) continue;
        // Quick perpendicular reject against bounding radius.
        const double perp_d = std::abs(to_box.x * dir.y - to_box.y * dir.x);
        if (perp_d > r) continue;
        const double t = ray_obb_distance(origin, dir, o.box);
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

}  // namespace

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
    const double rear_util = 0.5 * (s.utilization[RL] + s.utilization[RR]);
    const double rear_comb = 0.5 * (s.combined_slip[RL] + s.combined_slip[RR]);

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
    out[20] = safe_clamp(sc.multiplier / 5.0, 0.0, 1.0);
    out[21] = safe_clamp(sc.idle_time / 1.2, 0.0, 1.0);

    // [22..24] Previous gamepad axes.
    out[22] = safe_clamp(static_cast<double>(prev_pad.left_stick_x) / kAxisMax, -1.0, 1.0);
    out[23] = safe_clamp(static_cast<double>(prev_pad.right_trigger) / kAxisMax, 0.0, 1.0);
    out[24] = safe_clamp(static_cast<double>(prev_pad.left_trigger) / kAxisMax, 0.0, 1.0);

    // [25..40] 16 body-frame 360-degree bumper-clearance lidar rays.
    const Vec2 pos = is_finite(s.pos) ? s.pos : Vec2{};
    const Vec2 origin{pos.x + cy * vp.box_center_x, pos.y + sy * vp.box_center_x};
    const OBB car_obb{origin, {vp.half_length, vp.half_width}, yaw};
    const BodyRayTable& table = body_rays();
    for (std::size_t i = 0; i < 16; ++i) {
        const Vec2 dir{cy * table.cx[i] - sy * table.sy[i], sy * table.cx[i] + cy * table.sy[i]};
        const double raw_d = raycast_garage(g, origin, dir, 60.0);
        // Subtract car box extent along this local ray so 0 == bumper contact in every direction.
        const double rx = (std::abs(table.cx[i]) > 1e-6) ? (vp.half_length / std::abs(table.cx[i]))
                                                         : 1e6;
        const double ry = (std::abs(table.sy[i]) > 1e-6) ? (vp.half_width / std::abs(table.sy[i]))
                                                         : 1e6;
        const double car_extent = std::min(rx, ry);
        const double clearance = std::max(0.0, raw_d - car_extent);
        out[25 + i] = static_cast<float>(1.0 / (1.0 + clearance / 4.5));
    }

    // [41..45] 5 velocity-aligned forward rays (-30, -15, 0, +15, +30 deg around travel vector).
    const double travel_angle = (speed > 0.5) ? std::atan2(vy_w, vx_w) : yaw;
    constexpr std::array<double, 5> kVelOffsetsDeg{-30.0, -15.0, 0.0, 15.0, 30.0};
    for (std::size_t i = 0; i < 5; ++i) {
        const double a = travel_angle + kVelOffsetsDeg[i] * (kPi / 180.0);
        const Vec2 dir{std::cos(a), std::sin(a)};
        const double raw_d = raycast_garage(g, origin, dir, 60.0);
        const double lcx = cy * dir.x + sy * dir.y;
        const double lsy = -sy * dir.x + cy * dir.y;
        const double rx = (std::abs(lcx) > 1e-6) ? (vp.half_length / std::abs(lcx)) : 1e6;
        const double ry = (std::abs(lsy) > 1e-6) ? (vp.half_width / std::abs(lsy)) : 1e6;
        const double clearance = std::max(0.0, raw_d - std::min(rx, ry));
        out[41 + i] = static_cast<float>(1.0 / (1.0 + clearance / 7.0));
    }

    // [46..53] Nearest 2 pillars in car body frame (exact OBB gap for 1.5 m PILLAR CLIP zone).
    // Prefer pillars with enough clearance from walls and barriers to orbit cleanly; fall back to
    // any pillar if none have full orbit clearance.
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

    int best_idx[2] = {-1, -1};
    double best_d2[2] = {std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::infinity()};
    for (int pass = 0; pass < 2 && best_idx[0] < 0; ++pass) {
        for (std::size_t i = 0; i < g.obstacles.size(); ++i) {
            const Obstacle& o = g.obstacles[i];
            if (o.kind != ObstacleKind::Pillar) continue;
            if (pass == 0 && !pillar_orbitable(o)) continue;
            const Vec2 diff = o.box.center - origin;
            const double d2 = diff.x * diff.x + diff.y * diff.y;
            if (d2 < best_d2[0]) {
                best_d2[1] = best_d2[0];
                best_idx[1] = best_idx[0];
                best_d2[0] = d2;
                best_idx[0] = static_cast<int>(i);
            } else if (d2 < best_d2[1]) {
                best_d2[1] = d2;
                best_idx[1] = static_cast<int>(i);
            }
        }
    }

    const Vec2 vel_unit = (speed > 0.5) ? Vec2{vx_w / speed, vy_w / speed} : Vec2{cy, sy};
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
    out[54] = safe_clamp(sc.drift_time / 16.0, 0.0, 1.0);
    out[55] = s.manual ? 1.0f : 0.0f;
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
    int scrape_ticks = 0;
    double speed_sum = 0.0;
    double drift_beta_sum = 0.0;

    for (int t = 0; t < total_ticks; ++t) {
        const double prev_combo = sim.score().combo;
        const ControlInput in = driver.next_control(sim);
        if (in.shift != 0) ++m.shifts;
        sim.step(in);

        const DriftScore& sc = sim.score();
        const CarState& st = sim.state();
        const double spd = length(st.vel);
        speed_sum += spd;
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
        if (sc.scraping) ++scrape_ticks;
        // Detect combo-wiping impact (either combo dropped to 0 without banking, or impact speed
        // exceeded crash speed — detected via impulse when combo wasn't active too).
        if (prev_combo > 0.0 && sc.combo == 0.0 && sc.total <= m.banked_score + 1e-9) {
            ++m.impacts;
        } else if (prev_combo == 0.0 && sim.last_impact_impulse() > 0.0 &&
                   sim.last_impact_impulse() > params.mass * garage.combo_crash_speed * 0.5) {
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
    m.scrape_fraction = static_cast<double>(scrape_ticks) / static_cast<double>(total_ticks);
    m.mean_speed_ms = speed_sum / static_cast<double>(total_ticks);
    m.mean_beta_deg = (drift_ticks > 0) ? (drift_beta_sum / static_cast<double>(drift_ticks)) : 0.0;
    return m;
}

}  // namespace drift
