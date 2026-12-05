#include "drift/vehicle.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace drift {

namespace {

constexpr double kRadPerSecToRpm = 60.0 / kTau;

bool state_is_finite(const CarState& s) noexcept {
    if (!is_finite(s.pos) || !is_finite(s.vel) || !is_finite(s.yaw) || !is_finite(s.yaw_rate) ||
        !is_finite(s.steer_angle) || !is_finite(s.engine_rpm) || !is_finite(s.clutch_rpm) ||
        !is_finite(s.accel_long) || !is_finite(s.accel_lat)) {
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

}  // namespace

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

double engine_torque_curve(const EngineParams& e, double rpm) noexcept {
    if (!std::isfinite(rpm)) return 0.0;
    const auto& xs = e.curve_rpm;
    const auto& ys = e.curve_nm;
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
                  const std::array<double, kWheelCount>& surface_grip) noexcept {
    if (!(dt > 0.0) || !std::isfinite(dt)) return;
    const EngineParams& e = p.engine;

    double throttle = clamp01(std::isfinite(raw.throttle) ? raw.throttle : 0.0);
    double brake = clamp01(std::isfinite(raw.brake) ? raw.brake : 0.0);
    const double handbrake = clamp01(std::isfinite(raw.handbrake) ? raw.handbrake : 0.0);
    const double steer_in = std::clamp(std::isfinite(raw.steer) ? raw.steer : 0.0, -1.0, 1.0);

    const Vec2 v_local = local_velocity(s);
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
    const double beta = body_slip_angle(s);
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

    // ---------------------------------------------------------------- engine
    const double ratio = gear_ratio(e, s.gear);
    const double shaft_rpm = omega_axle * ratio * kRadPerSecToRpm;
    // Pulling the handbrake depresses the clutch so the engine does not fight rear lockup
    // and stays spooled on throttle for re-engagement on release.
    const double hb_t = clamp01((handbrake - 0.10) / 0.20);
    const double clutch_engage = 1.0 - hb_t * hb_t * (3.0 - 2.0 * hb_t);
    const double free_rpm_cap = lerp(e.launch_rpm, e.redline_rpm - 800.0, 1.0 - clutch_engage);
    const double clutch_target = lerp(e.idle_rpm, free_rpm_cap, throttle);
    s.clutch_rpm += (clutch_target - s.clutch_rpm) * (1.0 - std::exp(-dt / 0.12));
    s.engine_rpm =
        std::clamp(std::max(shaft_rpm * clutch_engage, s.clutch_rpm), e.idle_rpm, e.limiter_rpm + 250.0);

    if (s.limiter_cut_timer > 0.0) {
        s.limiter_cut_timer = std::max(0.0, s.limiter_cut_timer - dt);
    } else if (s.engine_rpm >= e.limiter_rpm) {
        s.limiter_cut_timer = std::max(e.limiter_cut_time, dt);
    }

    double engine_torque = 0.0;
    if (s.shift_timer > 0.0) {
        s.shift_timer = std::max(0.0, s.shift_timer - dt);
    } else {
        const double cut_scale = (s.limiter_cut_timer > 0.0) ? e.limiter_cut_scale : 1.0;
        engine_torque = engine_torque_curve(e, s.engine_rpm) * throttle * cut_scale;
        if (shaft_rpm > e.idle_rpm + 300.0) {
            engine_torque -= e.engine_brake_nm * (1.0 - throttle) * (s.engine_rpm / e.redline_rpm);
        }
    }
    const double axle_torque = engine_torque * ratio * e.drivetrain_efficiency * clutch_engage;

    // ---------------------------------------------------------------- steering
    const double steer_scale =
        lerp(1.0, p.high_speed_steer_scale, std::clamp((speed - 8.0) / 27.0, 0.0, 1.0));
    double steer_target = steer_in * p.max_steer * steer_scale;
    // Smooth speed-gated self-alignment (no v_local.x discontinuity across deep drift angles).
    const double spd_t = clamp01((speed - 1.5) / 3.0);
    const double spd_gate = spd_t * spd_t * (3.0 - 2.0 * spd_t);
    const double fwd_t = clamp01((2.53 - std::abs(beta)) / (2.53 - 1.83));  // 105..145 deg fade
    const double fwd_gate = (s.gear > 0) ? (fwd_t * fwd_t * (3.0 - 2.0 * fwd_t)) : 0.0;
    steer_target += p.countersteer_assist * spd_gate * fwd_gate * beta;
    steer_target = std::clamp(steer_target, -p.max_steer, p.max_steer);
    s.steer_angle = approach(s.steer_angle, steer_target, p.steer_rate * dt);

    // ---------------------------------------------------------------- loads
    s.load = compute_wheel_loads(p, s.accel_long, s.accel_lat);

    // ---------------------------------------------------------------- wheel kinematics
    std::array<Vec2, kWheelCount> v_wheel{};
    std::array<WheelContact, kWheelCount> contact{};
    std::array<double, kWheelCount> relaxed_tan_alpha{};
    for (std::size_t w = 0; w < kWheelCount; ++w) {
        const Vec2 r = p.wheel_offset(w);
        const Vec2 v_body = v_local + cross(s.yaw_rate, r);
        const double delta = (w < 2) ? s.steer_angle : 0.0;
        v_wheel[w] = rotate(v_body, -delta);
        const TireParams& tp = (w < 2) ? p.tire_front : p.tire_rear;
        // Exact-exponential stretched-string lateral deflection (Bernard & Clover SAE 950311).
        const double sigma_y = std::max(tp.relax_length_y, 1e-3);
        const double v_eff = std::hypot(v_wheel[w].x, std::max(tp.v_low, 1e-3));
        const double lam = v_eff / sigma_y;
        const double e_rel = std::exp(-lam * dt);
        const double u_ss = -sigma_y * v_wheel[w].y / v_eff;
        const double u_max = sigma_y * 12.0;
        const double u_y = std::clamp(u_ss + (s.tire_deflection_y[w] - u_ss) * e_rel, -u_max, u_max);
        s.tire_deflection_y[w] = u_y;
        relaxed_tan_alpha[w] = -u_y / sigma_y;

        Slip slip0 =
            compute_slip(v_wheel[w].x, v_wheel[w].y, s.wheel_omega[w] * p.wheel_radius, tp);
        slip0.tan_alpha = relaxed_tan_alpha[w];
        const TireForce f0 = compute_tire_force(slip0, s.load[w], tp, surface_grip[w]);
        contact[w] = {f0.kx_secant, v_wheel[w].x, slip0.denom};
    }

    // ---------------------------------------------------------------- wheel spin (implicit)
    // Ideal ABS for the foot brake: never let braking push slip beyond ~1.3x the peak, so the
    // fronts keep steering under braking. The handbrake bypasses ABS (it is meant to lock).
    auto abs_floor = [&](double omega, double omega_unbraked, const WheelContact& c,
                         const TireParams& tp) {
        if (!p.abs_enabled || brake <= 0.0 || std::abs(c.vx) < 1.0) return omega;
        const double limit = 1.3 * tp.kappa_peak;
        const double sgn = sign_of(c.vx);
        const double omega_abs = (c.vx - sgn * limit * c.denom) / p.wheel_radius;
        if (sgn > 0.0) return std::clamp(omega, std::min(omega_abs, omega_unbraked), omega_unbraked);
        return std::clamp(omega, omega_unbraked, std::max(omega_abs, omega_unbraked));
    };
    for (std::size_t w = FL; w <= FR; ++w) {
        const double w0 = s.wheel_omega[w];
        const double free = solve_wheel_speed(w0, p.front_wheel_inertia, p.wheel_radius, 0.0, 0.0,
                                              &contact[w], 1, dt);
        const double braked = solve_wheel_speed(w0, p.front_wheel_inertia, p.wheel_radius, 0.0,
                                                p.brake_front_nm * brake, &contact[w], 1, dt);
        s.wheel_omega[w] = abs_floor(braked, free, contact[w], p.tire_front);
    }
    {
        const double w0 = s.wheel_omega[RL];
        const double foot = 2.0 * p.brake_rear_nm * brake;
        const double hand = p.handbrake_nm * handbrake;
        const double free = solve_wheel_speed(w0, p.rear_axle_inertia, p.wheel_radius,
                                              axle_torque, 0.0, &contact[RL], 2, dt);
        double w_axle = solve_wheel_speed(w0, p.rear_axle_inertia, p.wheel_radius, axle_torque,
                                          foot + hand, &contact[RL], 2, dt);
        if (handbrake < 0.05) {
            const WheelContact mid{0.5 * (contact[RL].k + contact[RR].k),
                                   0.5 * (contact[RL].vx + contact[RR].vx),
                                   0.5 * (contact[RL].denom + contact[RR].denom)};
            w_axle = abs_floor(w_axle, free, mid, p.tire_rear);
        }
        s.wheel_omega[RL] = w_axle;  // locked differential (spool): both rear wheels share omega
        s.wheel_omega[RR] = w_axle;
    }

    // ---------------------------------------------------------------- tire forces
    Vec2 force_body{};
    double yaw_moment = 0.0;
    for (std::size_t w = 0; w < kWheelCount; ++w) {
        const TireParams& tp = (w < 2) ? p.tire_front : p.tire_rear;
        Slip slip = compute_slip(v_wheel[w].x, v_wheel[w].y, s.wheel_omega[w] * p.wheel_radius, tp);
        slip.tan_alpha = relaxed_tan_alpha[w];
        TireForce f = compute_tire_force(slip, s.load[w], tp, surface_grip[w]);
        // Load-scaled low-speed carcass damping fades cleanly to zero above 2 m/s (or sliding
        // sideways above 1.5 m/s) so creeping standstill decays monotonically without ringing.
        const double damp_vx = 1.0 - clamp01(std::abs(v_wheel[w].x) / 2.0);
        const double damp_vy = 1.0 - clamp01(std::abs(v_wheel[w].y) / 1.5);
        const double low_damp = damp_vx * damp_vx * damp_vy;
        if (low_damp > 0.0 && s.load[w] > 0.0) {
            const double fy_damp = -5.0 * s.load[w] * low_damp * v_wheel[w].y;
            const double max_fy = effective_mu(s.load[w], tp) * std::max(0.0, surface_grip[w]) * s.load[w];
            f.fy = std::clamp(f.fy + fy_damp, -max_fy, max_fy);
        }
        const double delta = (w < 2) ? s.steer_angle : 0.0;
        const Vec2 fb = rotate({f.fx, f.fy}, delta);
        force_body += fb;
        yaw_moment += cross(p.wheel_offset(w), fb);
        s.slip_ratio[w] = slip.kappa;
        s.slip_angle[w] = std::atan(slip.tan_alpha);
        s.utilization[w] = f.utilization;
        s.combined_slip[w] = f.combined_slip;
        s.wheel_angle[w] = wrap_angle(s.wheel_angle[w] + s.wheel_omega[w] * dt);
    }

    // Rolling resistance (smooth sign through zero) and aerodynamic drag.
    force_body.x -= p.rolling_resistance * p.mass * kGravity * std::tanh(v_local.x / 0.3);
    const Vec2 drag_world = s.vel * (-p.drag_coeff * speed);

    const Vec2 force_world = rotate(force_body, s.yaw) + drag_world;
    const Vec2 accel = force_world / p.mass;
    const Vec2 accel_body = rotate(accel, -s.yaw);

    // ---------------------------------------------------------------- integrate (semi-implicit)
    s.vel += accel * dt;
    s.yaw_rate += yaw_moment / p.yaw_inertia * dt;
    s.pos += s.vel * dt;
    s.yaw = wrap_angle(s.yaw + s.yaw_rate * dt);

    const double k = 1.0 - std::exp(-dt / std::max(p.load_lag, 1e-4));
    s.accel_long += (accel_body.x - s.accel_long) * k;
    s.accel_lat += (accel_body.y - s.accel_lat) * k;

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
    CarState out = b;
    out.pos = lerp(a.pos, b.pos, t);
    out.yaw = lerp_angle(a.yaw, b.yaw, t);
    out.vel = lerp(a.vel, b.vel, t);
    out.yaw_rate = lerp(a.yaw_rate, b.yaw_rate, t);
    out.steer_angle = lerp(a.steer_angle, b.steer_angle, t);
    out.accel_long = lerp(a.accel_long, b.accel_long, t);
    out.accel_lat = lerp(a.accel_lat, b.accel_lat, t);
    out.engine_rpm = lerp(a.engine_rpm, b.engine_rpm, t);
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
    }
    return out;
}

}  // namespace drift
