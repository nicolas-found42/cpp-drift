#include "drift/vehicle.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace drift {

namespace {

constexpr double kRadPerSecToRpm = 60.0 / kTau;

bool state_is_finite(const CarState& s) noexcept {
    if (!is_finite(s.pos) || !is_finite(s.vel) || !is_finite(s.yaw) || !is_finite(s.yaw_rate) ||
        !is_finite(s.steer_angle) || !is_finite(s.front_steer[0]) || !is_finite(s.front_steer[1]) ||
        !is_finite(s.engine_rpm) || !is_finite(s.clutch_rpm) || !is_finite(s.boost) ||
        !is_finite(s.clutch_engage) || !is_finite(s.diff_lock_nm) || !is_finite(s.accel_long) ||
        !is_finite(s.accel_lat) || !is_finite(s.accel_long_rate) || !is_finite(s.accel_lat_rate) ||
        !is_finite(s.inst_accel_lat) || !is_finite(s.sat_nm)) {
        return false;
    }
    for (std::size_t w = 0; w < kWheelCount; ++w) {
        if (!is_finite(s.wheel_omega[w]) || !is_finite(s.wheel_angle[w]) || !is_finite(s.load[w]) ||
            !is_finite(s.tire_deflection_y[w])) {
            return false;
        }
    }
    return true;
}

double gear_ratio(const EngineParams& e, int gear) noexcept {
    if (gear < 0) return -e.reverse_gear * e.final_drive;
    if (gear == 0) return 0.0;
    const auto idx = static_cast<std::size_t>(std::clamp(gear, 1, 5) - 1);
    return e.gears[idx] * e.final_drive;
}

/// Linearly-implicit (backward Euler with frozen secant stiffness) wheel-speed update.
/// Each contact contributes Fx = K * (omega*r - vx) / denom; solving
///   I * (w1 - w0) / dt = T - r * sum Fx(w1)
/// for w1 is unconditionally stable even when tire stiffness / denom is huge at low speed.
struct WheelContact {
    double k{0.0};      ///< secant stiffness (N per unit slip ratio)
    double vx{0.0};     ///< contact longitudinal speed (wheel frame)
    double denom{1.0};  ///< slip denominator
};

double solve_wheel_speed(double omega0, double inertia, double radius, double drive_torque,
                         double brake_torque, const WheelContact* contacts, std::size_t n,
                         double dt) noexcept {
    double sum_kv = 0.0;
    double sum_k = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum_kv += contacts[i].k * contacts[i].vx / contacts[i].denom;
        sum_k += contacts[i].k / contacts[i].denom;
    }
    const double h = dt * radius * radius * sum_k / inertia;
    const double free_omega =
        (omega0 + dt / inertia * (drive_torque + radius * sum_kv)) / (1.0 + h);
    // Brake torque acts toward zero and can at most stop the wheel (no reversal from braking).
    const double brake_dw = dt * std::max(brake_torque, 0.0) / (inertia * (1.0 + h));
    double omega = free_omega;
    if (free_omega > 0.0) {
        omega = std::max(0.0, free_omega - brake_dw);
    } else if (free_omega < 0.0) {
        omega = std::min(0.0, free_omega + brake_dw);
    }
    return std::isfinite(omega) ? omega : 0.0;
}

double interp_curve(const std::array<double, 10>& xs, const std::array<double, 10>& ys,
                    double rpm) noexcept {
    if (!std::isfinite(rpm)) return 0.0;
    if (rpm <= xs.front()) return ys.front();
    if (rpm >= xs.back()) return ys.back();
    for (std::size_t i = 1; i < xs.size(); ++i) {
        if (rpm <= xs[i]) {
            const double t = (rpm - xs[i - 1]) / (xs[i] - xs[i - 1]);
            return lerp(ys[i - 1], ys[i], t);
        }
    }
    return ys.back();
}

/// Exact SPD 2x2 implicit solve for slipping rear wheels coupled through reflected engine inertia
/// I_ref at the crown wheel (M_ii = I_w + 0.25*I_ref, M_12 = 0.25*I_ref), with brake clamp.
std::pair<double, double> solve_rear_pair_slip(double w_l0, double w_r0, double i_w, double i_ref,
                                               double radius, double t_l, double t_r,
                                               double brake_per_wheel, const WheelContact& c_l,
                                               const WheelContact& c_r, double dt) noexcept {
    const double m_diag = i_w + 0.25 * i_ref;
    const double m_off = 0.25 * i_ref;
    const double h_l = dt * radius * radius * c_l.k / c_l.denom;
    const double h_r = dt * radius * radius * c_r.k / c_r.denom;
    const double a = m_diag + h_l;
    const double d = m_diag + h_r;
    const double b = m_off;
    const double det = a * d - b * b;
    if (!(det > 1e-12)) return {0.0, 0.0};

    const double rhs_l = m_diag * w_l0 + m_off * w_r0 +
                         dt * (t_l + radius * c_l.k * c_l.vx / c_l.denom);
    const double rhs_r = m_off * w_l0 + m_diag * w_r0 +
                         dt * (t_r + radius * c_r.k * c_r.vx / c_r.denom);
    double w_l = (d * rhs_l - b * rhs_r) / det;
    double w_r = (-b * rhs_l + a * rhs_r) / det;

    // Brakes oppose rotation toward zero without reversing spin.
    const double brk = std::max(brake_per_wheel, 0.0);
    if (brk > 0.0) {
        const double dw_l = dt * brk / a;
        const double dw_r = dt * brk / d;
        if (w_l > 0.0) w_l = std::max(0.0, w_l - dw_l);
        else if (w_l < 0.0) w_l = std::min(0.0, w_l + dw_l);
        if (w_r > 0.0) w_r = std::max(0.0, w_r - dw_r);
        else if (w_r < 0.0) w_r = std::min(0.0, w_r + dw_r);
    }
    return {std::isfinite(w_l) ? w_l : 0.0, std::isfinite(w_r) ? w_r : 0.0};
}

}  // namespace

std::array<double, 10> engine_map_curve(EngineMap map) noexcept {
    switch (map) {
        case EngineMap::StreetTune: break;
        case EngineMap::Stock:
            // Series 8 factory map (280 PS @ 6,500, 314 Nm @ 5,000) resampled onto curve_rpm
            // from docs/physics-research.md §2.2; the 1,000 rpm grid puts peak power at
            // ~279 PS @ 7,000.
            return {95, 120, 175, 255, 298, 314, 308, 280, 228, 162};
    }
    return EngineParams{}.curve_nm;
}

const char* engine_map_name(EngineMap map) noexcept {
    switch (map) {
        case EngineMap::StreetTune: return "STREET 325PS";
        case EngineMap::Stock: return "STOCK 280PS";
    }
    return "";
}

DiffParams make_diff_preset(DiffType type) noexcept {
    switch (type) {
        case DiffType::TwoWayLsd:
            return {DiffType::TwoWayLsd, 75.0, 0.55, 0.45, 3.0};
        case DiffType::OnePointFiveWayLsd:
            return {DiffType::OnePointFiveWayLsd, 50.0, 0.50, 0.18, 3.0};
        case DiffType::Torsen:
            return {DiffType::Torsen, 0.0, 0.25, 0.25, 3.0};
        case DiffType::Spool:
            return {DiffType::Spool, 1e9, 1.0, 1.0, 1.0};
        case DiffType::Open:
            return {DiffType::Open, 0.0, 0.0, 0.0, 1.0};
    }
    return {};
}

const char* diff_name(DiffType type) noexcept {
    switch (type) {
        case DiffType::TwoWayLsd: return "2-WAY LSD";
        case DiffType::OnePointFiveWayLsd: return "1.5-WAY LSD";
        case DiffType::Torsen: return "OEM TORSEN";
        case DiffType::Spool: return "WELDED SPOOL";
        case DiffType::Open: return "OPEN DIFF";
    }
    return "2-WAY LSD";
}

std::array<double, kWheelCount> compute_wheel_loads(const VehicleParams& p, double a_long,
                                                    double a_lat) noexcept {
    const double total = p.mass * kGravity;
    const double l = p.wheelbase;
    const double a = p.cg_to_front;
    const double b = p.cg_to_rear();
    const double front_static = 0.5 * total * b / l;
    const double rear_static = 0.5 * total * a / l;
    std::array<double, kWheelCount> load{front_static, front_static, rear_static, rear_static};

    if (!std::isfinite(a_long)) a_long = 0.0;
    if (!std::isfinite(a_lat)) a_lat = 0.0;
    constexpr double kMaxAccel = 4.0 * kGravity;
    a_long = std::clamp(a_long, -kMaxAccel, kMaxAccel);
    a_lat = std::clamp(a_lat, -kMaxAccel, kMaxAccel);

    // Longitudinal: dF = m * a * h / L, moves rearward under acceleration.
    const double d_long = p.mass * a_long * p.cg_height / l;
    load[FL] -= 0.5 * d_long;
    load[FR] -= 0.5 * d_long;
    load[RL] += 0.5 * d_long;
    load[RR] += 0.5 * d_long;

    // Lateral: total roll moment m * a_lat * h shared by axles via roll stiffness distribution.
    // a_lat > 0 (accelerating left, i.e. turning left) loads the right-hand (outer) wheels.
    const double moment = p.mass * a_lat * p.cg_height;
    const double d_front = p.front_roll_share * moment / p.track_front;
    const double d_rear = (1.0 - p.front_roll_share) * moment / p.track_rear;
    load[FL] -= d_front;
    load[FR] += d_front;
    load[RL] -= d_rear;
    load[RR] += d_rear;

    // A wheel cannot pull the road: clamp, then renormalize so the sum stays m*g.
    double sum = 0.0;
    for (double& f : load) {
        if (!std::isfinite(f) || f < 0.0) f = 0.0;
        sum += f;
    }
    if (!(sum > 1e-9)) {
        return {front_static, front_static, rear_static, rear_static};
    }
    const double scale = total / sum;
    for (double& f : load) f *= scale;
    return load;
}

std::array<double, kWheelCount> compute_dynamic_wheel_loads(const VehicleParams& p,
                                                            double a_long_sprung,
                                                            double a_lat_sprung,
                                                            double a_lat_inst) noexcept {
    const double total = p.mass * kGravity;
    const double l = p.wheelbase;
    const double a = p.cg_to_front;
    const double b = p.cg_to_rear();
    const double front_static = 0.5 * total * b / l;
    const double rear_static = 0.5 * total * a / l;
    std::array<double, kWheelCount> load{front_static, front_static, rear_static, rear_static};

    constexpr double kMaxAccel = 4.0 * kGravity;
    const double ax = std::isfinite(a_long_sprung) ? std::clamp(a_long_sprung, -kMaxAccel, kMaxAccel) : 0.0;
    const double ay_s = std::isfinite(a_lat_sprung) ? std::clamp(a_lat_sprung, -kMaxAccel, kMaxAccel) : 0.0;
    const double ay_i = std::isfinite(a_lat_inst) ? std::clamp(a_lat_inst, -kMaxAccel, kMaxAccel) : 0.0;

    // Longitudinal: sprung pitch moment m * ax * h / L.
    const double d_long = p.mass * ax * p.cg_height / l;
    load[FL] -= 0.5 * d_long;
    load[FR] -= 0.5 * d_long;
    load[RL] += 0.5 * d_long;
    load[RR] += 0.5 * d_long;

    // Lateral: instantaneous roll-center geometric transfer + sprung elastic roll transfer.
    // Steady-state sum of axle roll moments equals m * a_lat * cg_height identically.
    const double h_rc_f = std::clamp(p.rc_height_front, 0.0, p.cg_height);
    const double h_rc_r = std::clamp(p.rc_height_rear, 0.0, p.cg_height);
    const double h_rc_cg = (b / l) * h_rc_f + (a / l) * h_rc_r;
    const double h_arm = std::max(0.0, p.cg_height - h_rc_cg);
    const double d_front = (p.mass * (b / l) * ay_i * h_rc_f +
                            p.front_roll_share * p.mass * ay_s * h_arm) /
                           p.track_front;
    const double d_rear = (p.mass * (a / l) * ay_i * h_rc_r +
                           (1.0 - p.front_roll_share) * p.mass * ay_s * h_arm) /
                          p.track_rear;
    load[FL] -= d_front;
    load[FR] += d_front;
    load[RL] -= d_rear;
    load[RR] += d_rear;

    double sum = 0.0;
    for (double& f : load) {
        if (!std::isfinite(f) || f < 0.0) f = 0.0;
        sum += f;
    }
    if (!(sum > 1e-9)) {
        return {front_static, front_static, rear_static, rear_static};
    }
    const double scale = total / sum;
    for (double& f : load) f *= scale;
    return load;
}

double engine_torque_curve(const EngineParams& e, double rpm) noexcept {
    return interp_curve(e.curve_rpm, e.curve_nm, rpm);
}

CarState make_rest_state(const VehicleParams& p, Vec2 pos, double yaw) noexcept {
    CarState s{};
    s.pos = pos;
    s.yaw = wrap_angle(yaw);
    s.load = compute_wheel_loads(p, 0.0, 0.0);
    s.engine_rpm = p.engine.idle_rpm;
    s.clutch_rpm = p.engine.idle_rpm;
    s.gear = 1;
    return s;
}

double body_slip_angle(const CarState& s) noexcept {
    const double speed = length(s.vel);
    if (!(speed > 0.5)) return 0.0;
    const Vec2 vl = local_velocity(s);
    return std::atan2(vl.y, vl.x);
}

void step_vehicle(const VehicleParams& p, CarState& s, const ControlInput& raw, double dt,
                  const std::array<double, kWheelCount>& surface_grip, Vec2 grade_accel) noexcept {
    if (!(dt > 0.0) || !std::isfinite(dt)) return;
    const EngineParams& e = p.engine;

    double throttle = clamp01(std::isfinite(raw.throttle) ? raw.throttle : 0.0);
    double brake = clamp01(std::isfinite(raw.brake) ? raw.brake : 0.0);
    const double handbrake = clamp01(std::isfinite(raw.handbrake) ? raw.handbrake : 0.0);
    const double clutch_in = clamp01(std::isfinite(raw.clutch) ? raw.clutch : 0.0);
    const double steer_in = std::clamp(std::isfinite(raw.steer) ? raw.steer : 0.0, -1.0, 1.0);
    std::array<double, kWheelCount> grip{};
    for (std::size_t w = 0; w < kWheelCount; ++w) {
        grip[w] = std::isfinite(surface_grip[w]) ? std::clamp(surface_grip[w], 0.0, 2.0) : 1.0;
    }

    const double cy = std::cos(s.yaw);
    const double sy = std::sin(s.yaw);
    const Vec2 v_local{cy * s.vel.x + sy * s.vel.y, -sy * s.vel.x + cy * s.vel.y};
    const double speed = length(s.vel);

    // ---------------------------------------------------------------- gearbox
    if (raw.toggle_auto) s.manual = !s.manual;
    if (raw.shift != 0 && s.shift_timer <= 0.0) {
        s.manual = true;
        int g = s.gear + (raw.shift > 0 ? 1 : -1);
        if (g == 0) g = (raw.shift > 0) ? 1 : (v_local.x < 1.0 ? -1 : 1);
        g = std::clamp(g, -1, 5);
        if (g != s.gear) {
            s.gear = g;
            s.shift_timer = e.shift_time;
        }
    }
    // Arcade reverse (auto mode only): hold brake at a standstill to back up; throttle selects 1st.
    // In manual mode, Q/E select gears explicitly and W/S always stay throttle/brake.
    if (!s.manual) {
        if (s.gear > 0 && brake > 0.1 && throttle < 0.05 && v_local.x < 0.3 && speed < 0.6) {
            s.gear = -1;
        } else if (s.gear < 0 && throttle > 0.1 && brake < 0.05 && v_local.x > -0.3 && speed < 0.6) {
            s.gear = 1;
        }
        if (s.gear < 0) std::swap(throttle, brake);
    }

    const double omega_axle = 0.5 * (s.wheel_omega[RL] + s.wheel_omega[RR]);
    const double rear_slip = 0.5 * (std::abs(s.slip_ratio[RL]) + std::abs(s.slip_ratio[RR]));
    const double rear_comb = 0.5 * (s.combined_slip[RL] + s.combined_slip[RR]);
    const double beta = (speed > 0.5) ? std::atan2(v_local.y, v_local.x) : 0.0;
    if (!s.manual && s.gear > 0 && s.shift_timer <= 0.0) {
        const double shaft_rpm = omega_axle * gear_ratio(e, s.gear) * kRadPerSecToRpm;
        // Hold gear while sliding, wheelspinning, or cycling the rev limiter so auto-shift
        // never interrupts a drift initiation or mid-corner slide.
        const bool steady_traction =
            rear_slip < 0.3 && rear_comb < 1.15 && std::abs(beta) < 0.15 && s.limiter_cut_timer <= 0.0;
        if (s.gear < 5 && shaft_rpm > e.upshift_rpm && steady_traction) {
            ++s.gear;
            s.shift_timer = e.shift_time;
        } else if (s.gear > 1 && shaft_rpm < e.downshift_rpm) {
            const double lower = omega_axle * gear_ratio(e, s.gear - 1) * kRadPerSecToRpm;
            if (lower < e.upshift_rpm - 900.0) {
                --s.gear;
                s.shift_timer = e.shift_time;
            }
        }
    }

    // ---------------------------------------------------------------- engine & sequential twin-turbo
    const double ratio = gear_ratio(e, s.gear);
    const double shaft_rpm = omega_axle * ratio * kRadPerSecToRpm;
    const double hb_t = clamp01((handbrake - 0.10) / 0.20);
    const double hb_engage = 1.0 - hb_t * hb_t * (3.0 - 2.0 * hb_t);
    const double pedal_engage = (s.shift_timer > 0.0) ? 0.0 : hb_engage * (1.0 - clutch_in);

    // Auto anti-stall / launch slip: only slips near standstill (< 2,200 shaft rpm) so a rolling
    // car stays fully locked in gear on throttle without unwanted mid-drift clutch slip.
    double auto_engage = 1.0;
    if (throttle <= 0.05) {
        auto_engage = clamp01((shaft_rpm - (e.idle_rpm - 150.0)) / 500.0);
    } else if (shaft_rpm < 2200.0) {
        const double rpm_t =
            clamp01((s.engine_rpm - 1500.0) / std::max(e.launch_rpm - 1500.0, 500.0));
        const double rpm_frac = rpm_t * rpm_t;
        const double shaft_frac = clamp01((shaft_rpm - 600.0) / 1600.0);
        auto_engage = std::max(rpm_frac, shaft_frac);
    }
    const double target_engage = pedal_engage * auto_engage;
    // Fast pedal release (~60 ms) for crisp clutch kicks, instant depress.
    s.clutch_engage = (target_engage < s.clutch_engage)
                          ? target_engage
                          : approach(s.clutch_engage, target_engage, 16.0 * dt);

    // Sequential twin Hitachi HT-12 boost envelope (SAE 941030): tiny primary turbo spools from
    // 1,200..2,600 rpm, brief ~13% transition dip around 4,500 rpm, full twin surge above 5,000.
    // Wastegate-limited boost saturates near ~65% throttle so partial-throttle drift modulation
    // remains crisp rather than quadratically sluggish.
    const double spool_rise = clamp01((s.engine_rpm - 1200.0) / 1400.0);
    const double base_env = spool_rise * spool_rise * (3.0 - 2.0 * spool_rise);
    const double d4500 = (s.engine_rpm - 4500.0) / 360.0;
    const double seq_dip = 1.0 - 0.13 * std::exp(-d4500 * d4500);
    const double thr_drive = clamp01(throttle / 0.65);
    const double boost_target = (s.shift_timer > 0.0) ? 0.0 : thr_drive * base_env * seq_dip;
    const double tau_spool = lerp(e.boost_spool_low, e.boost_spool_high,
                                  clamp01((s.engine_rpm - 2200.0) / 3000.0));
    const double tau_b = (boost_target > s.boost) ? tau_spool : e.boost_bov_tau;
    s.boost = clamp01(boost_target + (s.boost - boost_target) * std::exp(-dt / std::max(tau_b, 1e-4)));

    // Unloaded (clutch in, or wheels spinning freely) the 1-rotor residual torque out-revs the
    // cut, so an overshoot past the limiter cuts all fuel and holds the cut until rpm falls back.
    const bool full_cut = s.engine_rpm >= e.limiter_rpm + std::max(e.limiter_full_cut_rpm, 0.0);
    if (full_cut) {
        s.limiter_cut_timer = std::max({s.limiter_cut_timer, e.limiter_cut_time, dt});
    } else if (s.limiter_cut_timer > 0.0) {
        s.limiter_cut_timer = std::max(0.0, s.limiter_cut_timer - dt);
    } else if (s.engine_rpm >= e.limiter_rpm) {
        s.limiter_cut_timer = std::max(e.limiter_cut_time, dt);
    }

    // Interpolate both NA and WOT curves from one segment lookup.
    double t_na = 0.0;
    double t_wot = 0.0;
    if (std::isfinite(s.engine_rpm)) {
        if (s.engine_rpm <= e.curve_rpm.front()) {
            t_na = e.curve_na_nm.front();
            t_wot = e.curve_nm.front();
        } else if (s.engine_rpm >= e.curve_rpm.back()) {
            t_na = e.curve_na_nm.back();
            t_wot = e.curve_nm.back();
        } else {
            for (std::size_t i = 1; i < e.curve_rpm.size(); ++i) {
                if (s.engine_rpm <= e.curve_rpm[i]) {
                    const double t = (s.engine_rpm - e.curve_rpm[i - 1]) /
                                     (e.curve_rpm[i] - e.curve_rpm[i - 1]);
                    t_na = lerp(e.curve_na_nm[i - 1], e.curve_na_nm[i], t);
                    t_wot = lerp(e.curve_nm[i - 1], e.curve_nm[i], t);
                    break;
                }
            }
        }
    }
    const double t_full = t_na + s.boost * std::max(0.0, t_wot - t_na);
    double engine_torque = 0.0;
    double closed_drag = 0.0;  // the in-gear drag folded into engine_torque
    const bool shifting = s.shift_timer > 0.0;
    if (shifting) {
        s.shift_timer = std::max(0.0, s.shift_timer - dt);
        closed_drag = 0.45 * e.engine_brake_nm * (s.engine_rpm / e.redline_rpm);
        engine_torque = -closed_drag;
    } else {
        const double cut_scale =
            full_cut ? 0.0 : ((s.limiter_cut_timer > 0.0) ? e.limiter_cut_scale : 1.0);
        engine_torque = t_full * throttle * cut_scale;
        if (s.engine_rpm > e.idle_rpm + 250.0) {
            // With every rotor cut, rotor friction remains even at wide-open throttle.
            const double drag_share = full_cut ? std::max(0.6, 1.0 - throttle) : (1.0 - throttle);
            closed_drag = e.engine_brake_nm * drag_share * (s.engine_rpm / e.redline_rpm);
            engine_torque -= closed_drag;
        }
    }

    // ---------------------------------------------------------------- loads
    s.load = compute_dynamic_wheel_loads(p, s.accel_long, s.accel_lat, s.inst_accel_lat);

    // ---------------------------------------------------------------- steering (SAT-weighted + Ackermann)
    const double steer_scale =
        lerp(1.0, p.high_speed_steer_scale, std::clamp((speed - 8.0) / 27.0, 0.0, 1.0));
    double steer_target = steer_in * p.max_steer * steer_scale;
    // Smooth speed-gated self-alignment weighted by front axle load & grip (mechanical caster + SAT
    // authority grows under trail-braking load and lightens on slick concrete patches).
    const double spd_t = clamp01((speed - 1.5) / 3.0);
    const double spd_gate = spd_t * spd_t * (3.0 - 2.0 * spd_t);
    const double fwd_t = clamp01((2.53 - std::abs(beta)) / (2.53 - 1.83));  // 105..145 deg fade
    const double fwd_gate = (s.gear > 0) ? (fwd_t * fwd_t * (3.0 - 2.0 * fwd_t)) : 0.0;
    const double static_front = p.mass * kGravity * p.cg_to_rear() / p.wheelbase;
    const double front_load_ratio =
        (static_front > 1.0) ? ((s.load[FL] + s.load[FR]) / static_front) : 1.0;
    const double front_grip = 0.5 * (grip[FL] + grip[FR]);
    const double sat_weight =
        std::clamp(0.75 + 0.25 * front_load_ratio, 0.60, 1.18) * std::clamp(front_grip, 0.70, 1.10);
    steer_target += p.countersteer_assist * sat_weight * spd_gate * fwd_gate * beta;
    steer_target = std::clamp(steer_target, -p.max_steer, p.max_steer);
    s.steer_angle = approach(s.steer_angle, steer_target, p.steer_rate * dt);

    // Mild positive Ackermann geometry for FL/FR (clamped to +/-max_steer for wheel-well clearance).
    const double k_ack = std::clamp(p.ackermann_factor, 0.0, 1.0);
    if (k_ack > 1e-6 && std::abs(s.steer_angle) > 1e-7) {
        const double td = std::tan(s.steer_angle);
        const double half_kt = 0.5 * k_ack * p.track_front;
        const double den_l = std::max(0.25 * p.wheelbase, p.wheelbase - half_kt * td);
        const double den_r = std::max(0.25 * p.wheelbase, p.wheelbase + half_kt * td);
        s.front_steer[FL] = std::clamp(std::atan(p.wheelbase * td / den_l), -p.max_steer, p.max_steer);
        s.front_steer[FR] = std::clamp(std::atan(p.wheelbase * td / den_r), -p.max_steer, p.max_steer);
    } else {
        s.front_steer[FL] = s.steer_angle;
        s.front_steer[FR] = s.steer_angle;
    }

    // ---------------------------------------------------------------- wheel kinematics
    std::array<Vec2, kWheelCount> v_wheel{};
    std::array<WheelContact, kWheelCount> contact{};
    std::array<double, kWheelCount> relaxed_tan_alpha{};
    std::array<PreparedTireWheel, kWheelCount> tire_prep{};
    std::array<double, 2> cos_d{1.0, 1.0};
    std::array<double, 2> sin_d{0.0, 0.0};
    for (std::size_t w = 0; w < kWheelCount; ++w) {
        const Vec2 r = p.wheel_offset(w);
        const Vec2 v_body = v_local + cross(s.yaw_rate, r);
        if (w < 2) {
            // Evaluate the pair together before the checked array stores. Splitting them
            // can select different libm paths in sanitizer and release builds.
            const Vec2 steering = heading_vec(s.front_steer[w]);
            cos_d[w] = steering.x;
            sin_d[w] = steering.y;
            // rotate(v_body, -delta)
            v_wheel[w] = {cos_d[w] * v_body.x + sin_d[w] * v_body.y,
                          -sin_d[w] * v_body.x + cos_d[w] * v_body.y};
        } else {
            v_wheel[w] = v_body;
        }
        const TireParams& tp = (w < 2) ? p.tire_front : p.tire_rear;
        tire_prep[w] = prepare_tire_wheel(s.load[w], tp, grip[w]);
        // Exact-exponential stretched-string lateral deflection (Bernard & Clover SAE 950311).
        const double sigma_y = std::max(tp.relax_length_y, 1e-3);
        const double v_low = std::max(tp.v_low, 1e-3);
        const double v_eff = std::sqrt(v_wheel[w].x * v_wheel[w].x + v_low * v_low);
        const double lam = v_eff / sigma_y;
        const double e_rel = std::exp(-lam * dt);
        const double u_ss = -sigma_y * v_wheel[w].y / v_eff;
        const double u_max = sigma_y * 12.0;
        const double u_y = std::clamp(u_ss + (s.tire_deflection_y[w] - u_ss) * e_rel, -u_max, u_max);
        s.tire_deflection_y[w] = u_y;
        relaxed_tan_alpha[w] = -u_y / sigma_y;

        Slip slip0{};
        if (std::isfinite(v_wheel[w].x) && std::isfinite(v_wheel[w].y) &&
            std::isfinite(s.wheel_omega[w] * p.wheel_radius)) {
            slip0.denom = v_eff;
            slip0.kappa = (s.wheel_omega[w] * p.wheel_radius - v_wheel[w].x) / v_eff;
        }
        slip0.tan_alpha = relaxed_tan_alpha[w];
        const double kx = compute_tire_kx_secant_prepared(slip0, tire_prep[w]);
        contact[w] = {kx, v_wheel[w].x, slip0.denom};
    }

    // ---------------------------------------------------------------- wheel spin (implicit)
    // Ideal ABS for the foot brake: never let braking push slip beyond ~1.3x the peak, so the
    // fronts keep steering under braking. The handbrake bypasses ABS (it is meant to lock).
    auto abs_floor = [&](double omega, double omega_unbraked, const WheelContact& c,
                         const TireParams& tp) {
        if (!p.abs_enabled || brake <= 0.0 || std::abs(c.vx) < 0.5) return omega;
        const double limit = 1.10 * tp.kappa_peak;
        const double sgn = sign_of(c.vx);
        const double omega_abs = (c.vx - sgn * limit * c.denom) / p.wheel_radius;
        if (sgn > 0.0) return std::clamp(omega, std::min(omega_abs, omega_unbraked), omega_unbraked);
        return std::clamp(omega, omega_unbraked, std::max(omega_abs, omega_unbraked));
    };
    for (std::size_t w = FL; w <= FR; ++w) {
        const double w0 = s.wheel_omega[w];
        if (brake <= 0.0) {
            s.wheel_omega[w] = solve_wheel_speed(w0, p.front_wheel_inertia, p.wheel_radius, 0.0,
                                                 0.0, &contact[w], 1, dt);
        } else {
            const double free = solve_wheel_speed(w0, p.front_wheel_inertia, p.wheel_radius, 0.0,
                                                  0.0, &contact[w], 1, dt);
            const double braked = solve_wheel_speed(w0, p.front_wheel_inertia, p.wheel_radius, 0.0,
                                                    p.brake_front_nm * brake, &contact[w], 1, dt);
            s.wheel_omega[w] = abs_floor(braked, free, contact[w], p.tire_front);
        }
    }
    // ---------------------------------------------------------------- coupled clutch + 2x2 LSD
    {
        const double w_l0 = s.wheel_omega[RL];
        const double w_r0 = s.wheel_omega[RR];
        const double w_c0 = 0.5 * (w_l0 + w_r0);
        const double i_w = std::max(p.rear_wheel_inertia, 0.2);
        const double i_e = std::max(e.engine_inertia, 0.02);
        const double eta = e.drivetrain_efficiency;
        const double foot_per_wheel = p.brake_rear_nm * brake;
        const double hand_total = p.handbrake_nm * handbrake;
        const double brk_per_wheel = foot_per_wheel + 0.5 * hand_total;
        const double brk_total = 2.0 * brk_per_wheel;

        const double omega_e0 = s.engine_rpm / kRadPerSecToRpm;
        const double idle_omega = e.idle_rpm / kRadPerSecToRpm;
        const double max_omega = (e.limiter_rpm + 250.0) / kRadPerSecToRpm;
        const double t_cl_cap = s.clutch_engage * e.clutch_torque_nm;

        bool clutch_stuck = false;
        double axle_torque = 0.0;
        double i_ref = 0.0;
        double w_lock = w_c0;
        double omega_e1 = omega_e0;

        if (t_cl_cap > 1e-6 && std::abs(ratio) > 1e-6) {
            const double i_ref_full = eta * i_e * ratio * ratio;
            const double t_eff = eta * ratio * (engine_torque + i_e * (omega_e0 - ratio * w_c0) / dt);
            const double w_coupled = solve_wheel_speed(w_c0, 2.0 * i_w + i_ref_full, p.wheel_radius,
                                                       t_eff, brk_total, &contact[RL], 2, dt);
            const double t_cl_req = engine_torque - i_e * (ratio * w_coupled - omega_e0) / dt;
            if (std::abs(t_cl_req) <= t_cl_cap && ratio * w_coupled >= idle_omega * 0.9) {
                clutch_stuck = true;
                i_ref = i_ref_full;
                axle_torque = t_cl_req * ratio * eta;
                w_lock = w_coupled;
                omega_e1 = ratio * w_coupled;
            } else {
                const double t_cl = std::clamp(t_cl_req, -t_cl_cap, t_cl_cap);
                axle_torque = t_cl * ratio * eta;
                w_lock = solve_wheel_speed(w_c0, 2.0 * i_w, p.wheel_radius, axle_torque, brk_total,
                                           &contact[RL], 2, dt);
                omega_e1 = omega_e0 + (dt / i_e) * (engine_torque - t_cl);
            }
        } else {
            w_lock = solve_wheel_speed(w_c0, 2.0 * i_w, p.wheel_radius, 0.0, brk_total,
                                       &contact[RL], 2, dt);
            // Smooth idle governor keeps free-revving engine settled at idle without creeping wheels.
            const double t_idle = (omega_e0 < idle_omega && throttle <= 0.05)
                                      ? (idle_omega - omega_e0) * (i_e * 8.0)
                                      : 0.0;
            // Off throttle and declutched, the engine sheds rpm against its own friction and
            // pumping, which have a large constant part; ramp it in above idle for the governor.
            // Shifts keep their own tuned drag.
            double free_torque = engine_torque;
            if (shifting && throttle <= 0.05 && omega_e0 > idle_omega) {
                free_torque -= e.engine_brake_nm * 0.6 * (s.engine_rpm / e.redline_rpm);
            } else if (!shifting && throttle <= 0.05) {
                const double ramp = clamp01((s.engine_rpm - e.idle_rpm) / 250.0);
                const double drag =
                    e.free_rev_drag_nm + e.free_rev_drag_per_rpm * std::max(s.engine_rpm, 0.0);
                free_torque += closed_drag - ramp * std::max(drag, 0.0);
            }
            omega_e1 = omega_e0 + (dt / i_e) * (free_torque + t_idle);
        }

        // Compute differential locking torque capacity T_lock_cap for the active DiffType.
        double t_lock_cap = 0.0;
        switch (p.diff.type) {
            case DiffType::Open: t_lock_cap = 0.0; break;
            case DiffType::Spool: t_lock_cap = 1e9; break;
            case DiffType::TwoWayLsd:
            case DiffType::OnePointFiveWayLsd: {
                // Positive drive in forward (ratio > 0) gives axle_torque >= 0; in reverse
                // (ratio < 0) it gives axle_torque <= 0, so axle_torque * ratio >= 0 handles both.
                const double ramp =
                    (axle_torque * ratio >= 0.0) ? p.diff.accel_lock : p.diff.decel_lock;
                t_lock_cap = std::max(0.0, p.diff.preload_nm) + std::max(0.0, ramp) * std::abs(axle_torque);
                break;
            }
            case DiffType::Torsen: {
                const double tbr = std::max(p.diff.torsen_tbr, 1.0);
                const double k_t = (tbr - 1.0) / (2.0 * (tbr + 1.0));
                const double fx_l = effective_mu(s.load[RL], p.tire_rear) * p.tire_rear.mu_long_scale *
                                    grip[RL] * s.load[RL];
                const double fx_r = effective_mu(s.load[RR], p.tire_rear) * p.tire_rear.mu_long_scale *
                                    grip[RR] * s.load[RR];
                const double traction_cap = 0.5 * (tbr - 1.0) * std::min(fx_l, fx_r) * p.wheel_radius;
                t_lock_cap = std::min(k_t * std::abs(axle_torque), traction_cap);
                break;
            }
        }

        // Stick-slip 2x2 rear differential solve (exact closed form, unconditionally stable).
        const double t_tire_l =
            p.wheel_radius * contact[RL].k * (w_lock * p.wheel_radius - contact[RL].vx) / contact[RL].denom;
        const double t_tire_r =
            p.wheel_radius * contact[RR].k * (w_lock * p.wheel_radius - contact[RR].vx) / contact[RR].denom;
        const double t_lock_req = 0.5 * ((t_tire_r - t_tire_l) + (i_w / dt) * (w_l0 - w_r0));

        double w_l = w_lock;
        double w_r = w_lock;
        if (std::abs(t_lock_req) <= t_lock_cap) {
            s.diff_lock_nm = t_lock_req;
        } else {
            const double t_lock = std::clamp(t_lock_req, -t_lock_cap, t_lock_cap);
            s.diff_lock_nm = t_lock;
            // Drive torque split: 0.5*T_in - T_lock on RL, 0.5*T_in + T_lock on RR.
            const double t_drv_eff = clutch_stuck
                                         ? eta * ratio * (engine_torque + i_e * (omega_e0 - ratio * w_c0) / dt)
                                         : axle_torque;
            auto [wl_s, wr_s] =
                solve_rear_pair_slip(w_l0, w_r0, i_w, i_ref, p.wheel_radius,
                                     0.5 * t_drv_eff - t_lock, 0.5 * t_drv_eff + t_lock,
                                     brk_per_wheel, contact[RL], contact[RR], dt);
            w_l = wl_s;
            w_r = wr_s;
            if (clutch_stuck) omega_e1 = ratio * 0.5 * (w_l + w_r);
        }

        // Per-wheel rear ABS floor on foot brake (handbrake bypasses ABS to lock both rears).
        if (handbrake < 0.05 && brake > 0.0) {
            const double t_drv_eff = clutch_stuck
                                         ? eta * ratio * (engine_torque + i_e * (omega_e0 - ratio * w_c0) / dt)
                                         : axle_torque;
            const double t_l_free = 0.5 * t_drv_eff - s.diff_lock_nm;
            const double t_r_free = 0.5 * t_drv_eff + s.diff_lock_nm;
            auto [wl_free, wr_free] =
                solve_rear_pair_slip(w_l0, w_r0, i_w, i_ref, p.wheel_radius, t_l_free, t_r_free,
                                     0.0, contact[RL], contact[RR], dt);
            w_l = abs_floor(w_l, wl_free, contact[RL], p.tire_rear);
            w_r = abs_floor(w_r, wr_free, contact[RR], p.tire_rear);
            if (clutch_stuck) omega_e1 = ratio * 0.5 * (w_l + w_r);
        }

        s.wheel_omega[RL] = w_l;
        s.wheel_omega[RR] = w_r;
        s.engine_rpm = std::clamp(omega_e1, idle_omega, max_omega) * kRadPerSecToRpm;
        s.clutch_rpm = s.engine_rpm;
    }

    // ---------------------------------------------------------------- tire forces
    Vec2 force_body{};
    double yaw_moment = 0.0;
    double front_sat_nm = 0.0;
    for (std::size_t w = 0; w < kWheelCount; ++w) {
        const TireParams& tp = (w < 2) ? p.tire_front : p.tire_rear;
        Slip slip{};
        if (std::isfinite(v_wheel[w].x) && std::isfinite(v_wheel[w].y) &&
            std::isfinite(s.wheel_omega[w] * p.wheel_radius)) {
            slip.denom = contact[w].denom;
            slip.kappa = (s.wheel_omega[w] * p.wheel_radius - v_wheel[w].x) / slip.denom;
        }
        slip.tan_alpha = relaxed_tan_alpha[w];
        TireForce f = compute_tire_force_prepared(slip, tire_prep[w]);
        // Load-scaled low-speed carcass damping fades cleanly to zero above 2 m/s (or sliding
        // sideways above 1.5 m/s) so creeping standstill decays monotonically without ringing.
        const double damp_vx = 1.0 - clamp01(std::abs(v_wheel[w].x) / 2.0);
        const double damp_vy = 1.0 - clamp01(std::abs(v_wheel[w].y) / 1.5);
        const double low_damp = damp_vx * damp_vx * damp_vy;
        if (low_damp > 0.0 && s.load[w] > 0.0) {
            const double fy_damp = -5.0 * s.load[w] * low_damp * v_wheel[w].y;
            const double max_fy = effective_mu(s.load[w], tp) * grip[w] * s.load[w];
            f.fy = std::clamp(f.fy + fy_damp, -max_fy, max_fy);
        }
        const Vec2 fb = (w < 2) ? Vec2{cos_d[w] * f.fx - sin_d[w] * f.fy,
                                       sin_d[w] * f.fx + cos_d[w] * f.fy}
                                : Vec2{f.fx, f.fy};
        force_body += fb;
        yaw_moment += cross(p.wheel_offset(w), fb) + f.mz;
        if (w < 2) {
            // Total front kingpin self-aligning torque: collapsing pneumatic trail + persistent
            // mechanical caster trail (+6 deg 40 min on FD3S).
            front_sat_nm += f.mz - p.caster_trail * f.fy;
        }
        s.slip_ratio[w] = slip.kappa;
        s.slip_angle[w] = std::atan(slip.tan_alpha);
        s.utilization[w] = f.utilization;
        s.combined_slip[w] = f.combined_slip;
        s.wheel_angle[w] = wrap_angle(s.wheel_angle[w] + s.wheel_omega[w] * dt);
    }
    s.sat_nm = front_sat_nm;

    // Rolling resistance (smooth sign through zero) and aerodynamic drag.
    force_body.x -= p.rolling_resistance * p.mass * kGravity * std::tanh(v_local.x / 0.3);
    const Vec2 drag_world = s.vel * (-p.drag_coeff * speed);

    const Vec2 force_world{cy * force_body.x - sy * force_body.y + drag_world.x,
                           sy * force_body.x + cy * force_body.y + drag_world.y};
    const Vec2 safe_grade = is_finite(grade_accel) ? grade_accel : Vec2{};
    const Vec2 accel = force_world / p.mass + safe_grade;
    const Vec2 accel_body{cy * accel.x + sy * accel.y, -sy * accel.x + cy * accel.y};

    // Opt-in arcade stability assist: a restoring torque once body slip passes 0.62 rad and yaw
    // damping that grows with slip, sized for this yaw inertia; the yaw-rate cap follows below.
    const double assist = std::isfinite(p.stability_assist) ? std::clamp(p.stability_assist, 0.0, 1.0) : 0.0;
    if (assist > 0.0 && speed > 2.0) {
        const double inertia_scale = p.yaw_inertia / 1520.0;
        const double excess = std::max(0.0, std::abs(beta) - 0.62);
        yaw_moment += assist * inertia_scale *
                      (std::copysign(excess * 10500.0, beta) -
                       480.0 * s.yaw_rate * (1.0 + 0.85 * std::abs(beta)));
    }

    // ---------------------------------------------------------------- integrate (semi-implicit)
    s.vel += accel * dt;
    s.yaw_rate += yaw_moment / p.yaw_inertia * dt;
    if (assist > 0.0) {
        const double cap = 2.6 + (1.0 - assist) * 12.0;
        s.yaw_rate = std::clamp(s.yaw_rate, -cap, cap);
    }
    s.pos += s.vel * dt;
    s.yaw = wrap_angle(s.yaw + s.yaw_rate * dt);

    // Damped 2nd-order sprung pitch & roll oscillators (symplectic Euler; omega*dt ~= 0.054 << 2).
    constexpr double kMaxOscAccel = 4.0 * kGravity;
    const double ax_t = std::clamp(accel_body.x, -kMaxOscAccel, kMaxOscAccel);
    const double ay_t = std::clamp(accel_body.y, -kMaxOscAccel, kMaxOscAccel);
    const double wp = std::max(p.pitch_omega, 1.0);
    const double zp = std::clamp(p.pitch_zeta, 0.15, 2.0);
    const double wr = std::max(p.roll_omega, 1.0);
    const double zr = std::clamp(p.roll_zeta, 0.15, 2.0);
    s.accel_long_rate += (wp * wp * (ax_t - s.accel_long) - 2.0 * zp * wp * s.accel_long_rate) * dt;
    s.accel_long += s.accel_long_rate * dt;
    s.accel_lat_rate += (wr * wr * (ay_t - s.accel_lat) - 2.0 * zr * wr * s.accel_lat_rate) * dt;
    s.accel_lat += s.accel_lat_rate * dt;
    s.inst_accel_lat = ay_t;

    s.throttle = throttle;
    s.brake = brake;
    s.handbrake = handbrake;

    if (!state_is_finite(s)) {
        // Defensive: never let a NaN escape into rendering or the next step.
        const Vec2 pos = is_finite(s.pos) ? s.pos : Vec2{};
        const double yaw = is_finite(s.yaw) ? s.yaw : 0.0;
        s = make_rest_state(p, pos, yaw);
    }
}

CarState interpolate(const CarState& a, const CarState& b, double alpha) noexcept {
    const double t = clamp01(std::isfinite(alpha) ? alpha : 1.0);
    if (t <= 0.0) return a;
    if (t >= 1.0) return b;
    CarState out = b;
    out.pos = lerp(a.pos, b.pos, t);
    out.pos_z = lerp(a.pos_z, b.pos_z, t);
    out.road_pitch = lerp(a.road_pitch, b.road_pitch, t);
    out.road_roll = lerp(a.road_roll, b.road_roll, t);
    out.yaw = lerp_angle(a.yaw, b.yaw, t);
    out.vel = lerp(a.vel, b.vel, t);
    out.yaw_rate = lerp(a.yaw_rate, b.yaw_rate, t);
    out.steer_angle = lerp(a.steer_angle, b.steer_angle, t);
    out.front_steer[FL] = lerp(a.front_steer[FL], b.front_steer[FL], t);
    out.front_steer[FR] = lerp(a.front_steer[FR], b.front_steer[FR], t);
    out.accel_long = lerp(a.accel_long, b.accel_long, t);
    out.accel_lat = lerp(a.accel_lat, b.accel_lat, t);
    out.accel_long_rate = lerp(a.accel_long_rate, b.accel_long_rate, t);
    out.accel_lat_rate = lerp(a.accel_lat_rate, b.accel_lat_rate, t);
    out.inst_accel_lat = lerp(a.inst_accel_lat, b.inst_accel_lat, t);
    out.sat_nm = lerp(a.sat_nm, b.sat_nm, t);
    out.engine_rpm = lerp(a.engine_rpm, b.engine_rpm, t);
    out.clutch_rpm = lerp(a.clutch_rpm, b.clutch_rpm, t);
    out.boost = lerp(a.boost, b.boost, t);
    out.clutch_engage = lerp(a.clutch_engage, b.clutch_engage, t);
    out.diff_lock_nm = lerp(a.diff_lock_nm, b.diff_lock_nm, t);
    out.throttle = lerp(a.throttle, b.throttle, t);
    out.brake = lerp(a.brake, b.brake, t);
    out.handbrake = lerp(a.handbrake, b.handbrake, t);
    for (std::size_t w = 0; w < kWheelCount; ++w) {
        out.wheel_omega[w] = lerp(a.wheel_omega[w], b.wheel_omega[w], t);
        out.wheel_angle[w] = lerp_angle(a.wheel_angle[w], b.wheel_angle[w], t);
        out.load[w] = lerp(a.load[w], b.load[w], t);
        out.slip_ratio[w] = lerp(a.slip_ratio[w], b.slip_ratio[w], t);
        out.slip_angle[w] = lerp(a.slip_angle[w], b.slip_angle[w], t);
        out.utilization[w] = lerp(a.utilization[w], b.utilization[w], t);
        out.combined_slip[w] = lerp(a.combined_slip[w], b.combined_slip[w], t);
        out.tire_deflection_y[w] = lerp(a.tire_deflection_y[w], b.tire_deflection_y[w], t);
    }
    return out;
}

}  // namespace drift
