#include "drift/collision.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace drift {

std::array<Vec2, 4> OBB::corners() const noexcept {
    const auto [ax, ay] = axes();
    const Vec2 ex = ax * half.x;
    const Vec2 ey = ay * half.y;
    return {center + ex + ey, center - ex + ey, center - ex - ey, center + ex - ey};
}

namespace {

struct Interval {
    double lo;
    double hi;
};

Interval project(const std::array<Vec2, 4>& pts, Vec2 axis) noexcept {
    Interval iv{std::numeric_limits<double>::max(), std::numeric_limits<double>::lowest()};
    for (const Vec2& p : pts) {
        const double d = dot(p, axis);
        iv.lo = std::min(iv.lo, d);
        iv.hi = std::max(iv.hi, d);
    }
    return iv;
}

/// Average of the points whose projection on `axis` is within tol of the extreme.
Vec2 support_average(const std::array<Vec2, 4>& pts, Vec2 axis, bool take_min) noexcept {
    double extreme = take_min ? std::numeric_limits<double>::max()
                              : std::numeric_limits<double>::lowest();
    for (const Vec2& p : pts) {
        const double d = dot(p, axis);
        extreme = take_min ? std::min(extreme, d) : std::max(extreme, d);
    }
    constexpr double kTol = 0.02;  // 2 cm: treats nearly-parallel faces as face contact
    Vec2 sum{};
    int count = 0;
    for (const Vec2& p : pts) {
        const double d = dot(p, axis);
        if (std::abs(d - extreme) <= kTol) {
            sum += p;
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : pts[0];
}

}  // namespace

Contact collide_obb_obb(const OBB& car, const OBB& obstacle) noexcept {
    Contact c{};
    const Vec2 d = car.center - obstacle.center;
    const double r = car.bounding_radius() + obstacle.bounding_radius();
    if (length_sq(d) > r * r) return c;  // broad phase

    const auto car_pts = car.corners();
    const auto obs_pts = obstacle.corners();
    const auto car_axes = car.axes();
    const auto obs_axes = obstacle.axes();
    const std::array<Vec2, 4> axes{obs_axes[0], obs_axes[1], car_axes[0], car_axes[1]};

    double best_depth = std::numeric_limits<double>::max();
    Vec2 best_axis{};
    std::size_t best_index = 0;
    for (std::size_t i = 0; i < axes.size(); ++i) {
        const Vec2 axis = axes[i];
        const Interval a = project(car_pts, axis);
        const Interval b = project(obs_pts, axis);
        // Distance the car must travel along -axis / +axis to clear the obstacle. Using both
        // (rather than the raw interval overlap) stays correct when one interval contains the
        // other, e.g. a 4.3 m car straddling a 0.9 m pillar.
        const double push_neg = a.hi - b.lo;
        const double push_pos = b.hi - a.lo;
        if (push_neg <= 0.0 || push_pos <= 0.0) return c;  // separating axis found
        const bool positive = (push_pos < push_neg) || (push_pos == push_neg && dot(axis, d) >= 0.0);
        const double depth = positive ? push_pos : push_neg;
        if (depth < best_depth) {
            best_depth = depth;
            best_axis = positive ? axis : -axis;
            best_index = i;
        }
    }
    c.hit = true;
    c.depth = best_depth;
    c.normal = best_axis;
    if (best_index < 2) {
        // Obstacle face: car's deepest corner(s) along -normal.
        c.point = support_average(car_pts, c.normal, /*take_min=*/true);
    } else {
        // Car face: obstacle's deepest corner(s) along +normal.
        c.point = support_average(obs_pts, c.normal, /*take_min=*/false);
    }
    return c;
}

Contact collide_obb_wall(const OBB& car, const Wall& wall) noexcept {
    Contact c{};
    const auto pts = car.corners();
    double min_d = std::numeric_limits<double>::max();
    for (const Vec2& p : pts) min_d = std::min(min_d, dot(wall.normal, p) - wall.offset);
    if (min_d >= 0.0) return c;
    c.hit = true;
    c.depth = -min_d;
    c.normal = wall.normal;
    c.point = support_average(pts, wall.normal, /*take_min=*/true);
    return c;
}

ImpulseResult apply_contact_impulse(RigidBody2D& body, const Contact& c, double restitution,
                                    double friction) noexcept {
    ImpulseResult out{};
    if (!c.hit || !is_finite(c.normal) || !is_finite(c.point)) return out;
    const Vec2 n = c.normal;
    const Vec2 r = c.point - body.pos;
    const Vec2 v_contact = body.vel + cross(body.yaw_rate, r);
    const double vn = dot(v_contact, n);
    if (vn >= 0.0) return out;

    const double rn = cross(r, n);
    const double k_n = body.inv_mass + rn * rn * body.inv_inertia;
    if (!(k_n > 0.0)) return out;
    const double jn = -(1.0 + std::clamp(restitution, 0.0, 1.0)) * vn / k_n;
    body.vel += n * (jn * body.inv_mass);
    body.yaw_rate += rn * jn * body.inv_inertia;
    out.normal_impulse = jn;

    // Coulomb friction along the tangent, limited by mu * jn.
    const Vec2 t = perp(n);
    const Vec2 v2 = body.vel + cross(body.yaw_rate, r);
    const double vt = dot(v2, t);
    const double rt = cross(r, t);
    const double k_t = body.inv_mass + rt * rt * body.inv_inertia;
    if (k_t > 0.0) {
        const double limit = std::max(friction, 0.0) * jn;
        const double jt = std::clamp(-vt / k_t, -limit, limit);
        body.vel += t * (jt * body.inv_mass);
        body.yaw_rate += rt * jt * body.inv_inertia;
        out.tangent_impulse = jt;
    }
    // The friction impulse couples into spin and can make the contact point approach again;
    // remove any residual approach velocity with a purely plastic normal impulse.
    const double vn_after = dot(body.vel + cross(body.yaw_rate, r), n);
    if (vn_after < 0.0) {
        const double jc = -vn_after / k_n;
        body.vel += n * (jc * body.inv_mass);
        body.yaw_rate += rn * jc * body.inv_inertia;
        out.normal_impulse += jc;
    }
    return out;
}

}  // namespace drift
