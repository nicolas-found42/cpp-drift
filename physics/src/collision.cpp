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

/// Clip a 2D segment [p0, p1] to the half-space dot(p, n) <= max_d (Sutherland-Hodgman).
int clip_segment_to_plane(Vec2 p0, Vec2 p1, Vec2 n, double max_d, Vec2 out[2]) noexcept {
    const double d0 = dot(p0, n) - max_d;
    const double d1 = dot(p1, n) - max_d;
    int count = 0;
    if (d0 <= 0.0) out[count++] = p0;
    if (d1 <= 0.0) out[count++] = p1;
    if ((d0 < 0.0 && d1 > 0.0) || (d0 > 0.0 && d1 < 0.0)) {
        const double t = d0 / (d0 - d1);
        out[count++] = lerp(p0, p1, std::clamp(t, 0.0, 1.0));
    }
    return count;
}

/// 2D Box2D-style incident-edge clipping against the reference face side planes so fender/bumper
/// clips yield contact points strictly on the overlapping segment rather than a box midpoint.
Vec2 clipped_contact_point(const OBB& ref_box, Vec2 ref_normal, const OBB& inc_box) noexcept {
    const auto ref_axes = ref_box.axes();
    const bool use_x = std::abs(dot(ref_normal, ref_axes[0])) > 0.5;
    const double ref_extent = use_x ? ref_box.half.x : ref_box.half.y;
    const Vec2 side_axis = use_x ? ref_axes[1] : ref_axes[0];
    const double side_extent = use_x ? ref_box.half.y : ref_box.half.x;
    const double ref_plane = dot(ref_box.center, ref_normal) + ref_extent;
    const double side_center = dot(ref_box.center, side_axis);

    // Incident edge: face of inc_box whose outward normal is most anti-parallel to ref_normal.
    const auto inc_axes = inc_box.axes();
    const double d0 = dot(inc_axes[0], -ref_normal);
    const double d1 = dot(inc_axes[1], -ref_normal);
    Vec2 face_center{};
    Vec2 face_half_vec{};
    if (std::abs(d0) >= std::abs(d1)) {
        const Vec2 inc_n = (d0 >= 0.0) ? inc_axes[0] : -inc_axes[0];
        face_center = inc_box.center + inc_n * inc_box.half.x;
        face_half_vec = inc_axes[1] * inc_box.half.y;
    } else {
        const Vec2 inc_n = (d1 >= 0.0) ? inc_axes[1] : -inc_axes[1];
        face_center = inc_box.center + inc_n * inc_box.half.y;
        face_half_vec = inc_axes[0] * inc_box.half.x;
    }
    const Vec2 seg0 = face_center - face_half_vec;
    const Vec2 seg1 = face_center + face_half_vec;

    Vec2 clip1[2]{};
    const int n1 = clip_segment_to_plane(seg0, seg1, side_axis, side_center + side_extent, clip1);
    if (n1 < 2) return (n1 == 1) ? clip1[0] : face_center;

    Vec2 clip2[2]{};
    const int n2 = clip_segment_to_plane(clip1[0], clip1[1], -side_axis, -side_center + side_extent,
                                         clip2);
    if (n2 == 0) return face_center;
    if (n2 == 1) return clip2[0];

    Vec2 sum{};
    int kept = 0;
    for (int i = 0; i < n2; ++i) {
        if (dot(clip2[i], ref_normal) <= ref_plane + 1e-6) {
            sum += clip2[i];
            ++kept;
        }
    }
    if (kept > 0) return sum / static_cast<double>(kept);
    return (dot(clip2[0], ref_normal) <= dot(clip2[1], ref_normal)) ? clip2[0] : clip2[1];
}

}  // namespace

Contact collide_obb_obb(const OBB& car, const OBB& obstacle) noexcept {
    Contact c{};
    const Vec2 d = car.center - obstacle.center;
    // half.x + half.y bounds the bounding radius, so this rejects only pairs the radius test would.
    const double reach = car.half.x + car.half.y + obstacle.half.x + obstacle.half.y;
    if (std::abs(d.x) > reach || std::abs(d.y) > reach) return c;
    const double r = car.bounding_radius() + obstacle.bounding_radius();
    if (length_sq(d) > r * r) return c;  // broad phase

    const auto car_axes = car.axes();
    const auto obs_axes = obstacle.axes();
    const Vec2 car_ex = car_axes[0] * car.half.x;
    const Vec2 car_ey = car_axes[1] * car.half.y;
    const std::array<Vec2, 4> car_pts{car.center + car_ex + car_ey, car.center - car_ex + car_ey,
                                      car.center - car_ex - car_ey, car.center + car_ex - car_ey};
    const Vec2 obs_ex = obs_axes[0] * obstacle.half.x;
    const Vec2 obs_ey = obs_axes[1] * obstacle.half.y;
    const std::array<Vec2, 4> obs_pts{obstacle.center + obs_ex + obs_ey, obstacle.center - obs_ex + obs_ey,
                                      obstacle.center - obs_ex - obs_ey, obstacle.center + obs_ex - obs_ey};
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
        // Obstacle owns the reference face (outward normal == +c.normal); clip car incident edge.
        c.point = clipped_contact_point(obstacle, c.normal, car);
    } else {
        // Car owns the reference face (outward normal == -c.normal); clip obstacle incident edge.
        c.point = clipped_contact_point(car, -c.normal, obstacle);
    }
    return c;
}

Contact collide_obb_wall(const OBB& car, const Wall& wall) noexcept {
    Contact c{};
    // No corner is further than half.x + half.y from the centre, so a car this far in is clear.
    if (dot(wall.normal, car.center) - wall.offset > car.half.x + car.half.y) return c;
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
    // Suppress micro-bounce chatter on gentle scraping contacts while keeping full restitution
    // on genuine impacts (plastic below 1.0 m/s approach, full restitution above 2.5 m/s).
    const double rest_scale = std::clamp((-vn - 1.0) / 1.5, 0.0, 1.0);
    const double eff_restitution = std::clamp(restitution, 0.0, 1.0) * rest_scale;
    const double jn = -(1.0 + eff_restitution) * vn / k_n;
    body.vel += n * (jn * body.inv_mass);
    body.yaw_rate += rn * jn * body.inv_inertia;
    out.normal_impulse = jn;
    out.normal_speed = -vn;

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
