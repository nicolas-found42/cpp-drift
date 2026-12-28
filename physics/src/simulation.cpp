#include "drift/simulation.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace drift {

void update_drift_score(DriftScore& sc, const CarState& s, double dt, bool impact, double pillar_gap,
                        bool contact) noexcept {
    const double beta = body_slip_angle(s);
    const double beta_deg = std::abs(beta) * 180.0 / kPi;
    const double speed = length(s.vel);
    sc.angle_deg = (speed > 1.0 && s.gear > 0 && beta_deg < 135.0) ? beta_deg : 0.0;

    if (impact) {
        sc.combo = 0.0;
        sc.multiplier = 1.0;
        sc.drift_time = 0.0;
        sc.drifting = false;
        sc.near_pillar = false;
        sc.scraping = contact;
        sc.idle_time = 0.0;
        sc.links = 0;
        return;
    }

    // Gate on total speed (not vl.x) so high-angle entries (>70 deg) score properly, with
    // small angle hysteresis to avoid low-angle boundary flicker.
    const double min_angle = sc.drifting ? 10.0 : 12.0;
    const bool was_drifting = sc.drifting;
    sc.drifting = s.gear > 0 && speed > 4.5 && beta_deg > min_angle && beta_deg < 115.0;
    sc.scraping = contact;
    sc.near_pillar = sc.drifting && !contact && pillar_gap <= kPillarClipGap;
    if (sc.drifting) {
        if (!was_drifting && sc.combo > 0.0) ++sc.links;  // caught again inside the grace window
        sc.idle_time = 0.0;
        if (!contact) {
            const double bonus = sc.near_pillar ? kPillarClipBonus : 1.0;
            sc.drift_time += dt * bonus;
            sc.multiplier = std::min(5.0, 1.0 + 0.5 * std::floor(sc.drift_time / 2.0));
            sc.combo += beta_deg * speed * 0.1 * sc.multiplier * bonus * dt;
        }
    } else if (sc.combo > 0.0) {
        // Freeze drift_time & multiplier through the 1.2 s transition grace window so S-turn
        // direction switches keep chaining; reset only on bank-out.
        sc.idle_time += dt;
        if (sc.idle_time > 1.2) {
            sc.total += sc.combo;
            sc.best_combo = std::max(sc.best_combo, sc.combo);
            sc.combo = 0.0;
            sc.multiplier = 1.0;
            sc.drift_time = 0.0;
            sc.idle_time = 0.0;
            sc.links = 0;
        }
    } else {
        sc.drift_time = 0.0;
        sc.multiplier = 1.0;
        sc.links = 0;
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

void Simulation::reset() {
    current_ = make_rest_state(params_, garage_.spawn_pos, garage_.spawn_yaw);
    previous_ = current_;
    shaped_ = ControlInput{};
    score_ = DriftScore{};
    last_impact_ = 0.0;
    ticks_ = 0;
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
                              : deepest_contact(garage_, car_box(s));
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
    std::array<double, kWheelCount> wheel_grip{1.0, 1.0, 1.0, 1.0};
    if (garage_.surface_variation) {
        const double cy = std::cos(next.yaw);
        const double sy = std::sin(next.yaw);
        for (std::size_t w = 0; w < kWheelCount; ++w) {
            const Vec2 o = params_.wheel_offset(w);
            const Vec2 wp{next.pos.x + cy * o.x - sy * o.y, next.pos.y + sy * o.x + cy * o.y};
            wheel_grip[w] = surface_grip_at(garage_, wp);
        }
    }
    step_vehicle(params_, next, shaped_, dt, wheel_grip);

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
        // Anti-tunneling: test intermediate poses no further apart than kMaxSweepStep (pillars
        // are 0.9 m wide), stop at the first pose in contact and let the resolver push out from
        // the correct side.
        const double hx = params_.half_length + std::abs(params_.box_center_x);
        const double radius = std::sqrt(hx * hx + params_.half_width * params_.half_width);
        const double dyaw = wrap_angle(next.yaw - current_.yaw);
        const double travel = length(next.pos - current_.pos) + std::abs(dyaw) * radius;
        const int n = std::clamp(static_cast<int>(std::ceil(travel / kMaxSweepStep)), 1, 512);
        for (int k = 1; k <= n; ++k) {
            const Vec2 probe_pos = (k == n) ? next.pos
                                            : lerp(current_.pos, next.pos,
                                                   static_cast<double>(k) / static_cast<double>(n));
            const double probe_yaw = (k == n) ? next.yaw
                                              : wrap_angle(current_.yaw + dyaw * (static_cast<double>(k) /
                                                                                  static_cast<double>(n)));
            const Contact hit = deepest_contact(garage_, box_at(probe_pos, probe_yaw));
            if (hit.hit) {
                next.pos = probe_pos;
                next.yaw = probe_yaw;
                sweep_contact = hit;
                have_initial_contact = true;
                break;
            }
        }
        if (!have_initial_contact) {
            // The final probe k == n already proved next is clear; skip re-testing in resolve_contacts.
            have_initial_contact = true;
        }
    }

    const Contacts contacts =
        resolve_contacts(next, have_initial_contact ? &sweep_contact : nullptr);
    last_impact_ = contacts.max_impulse;
    current_ = next;
    const bool combo_crash = contacts.max_speed > garage_.combo_crash_speed;
    // update_drift_score only inspects pillar_gap when not crashing, not touching, in a forward
    // gear, and moving faster than 4.5 m/s.
    double pillar_gap = std::numeric_limits<double>::infinity();
    if (!combo_crash && !contacts.touched && current_.gear > 0 &&
        length_sq(current_.vel) > 4.5 * 4.5) {
        pillar_gap = pillar_clearance(garage_, box_at(current_.pos, current_.yaw), kPillarClipGap);
    }
    update_drift_score(score_, current_, dt, combo_crash, pillar_gap, contacts.touched);
    ++ticks_;
}

}  // namespace drift
