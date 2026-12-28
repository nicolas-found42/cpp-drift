// drift/math.hpp — minimal 2D math for the headless simulation.
// No platform, window-server, SDL2 or Metal dependencies.
#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>

namespace drift {

inline constexpr double kPi  = std::numbers::pi;
inline constexpr double kTau = 2.0 * std::numbers::pi;
inline constexpr double kGravity = 9.81;

struct Vec2 {
    double x{0.0};
    double y{0.0};

    constexpr Vec2 operator+(Vec2 o) const noexcept { return {x + o.x, y + o.y}; }
    constexpr Vec2 operator-(Vec2 o) const noexcept { return {x - o.x, y - o.y}; }
    constexpr Vec2 operator-() const noexcept { return {-x, -y}; }
    constexpr Vec2 operator*(double s) const noexcept { return {x * s, y * s}; }
    constexpr Vec2 operator/(double s) const noexcept { return {x / s, y / s}; }
    constexpr Vec2& operator+=(Vec2 o) noexcept { x += o.x; y += o.y; return *this; }
    constexpr Vec2& operator-=(Vec2 o) noexcept { x -= o.x; y -= o.y; return *this; }
    constexpr Vec2& operator*=(double s) noexcept { x *= s; y *= s; return *this; }
    constexpr bool operator==(const Vec2&) const noexcept = default;
};

constexpr Vec2 operator*(double s, Vec2 v) noexcept { return v * s; }
constexpr double dot(Vec2 a, Vec2 b) noexcept { return a.x * b.x + a.y * b.y; }
/// z-component of the 3D cross product (a.x, a.y, 0) x (b.x, b.y, 0).
constexpr double cross(Vec2 a, Vec2 b) noexcept { return a.x * b.y - a.y * b.x; }
/// Counter-clockwise perpendicular.
constexpr Vec2 perp(Vec2 v) noexcept { return {-v.y, v.x}; }
/// omega (scalar, about +z) x r
constexpr Vec2 cross(double w, Vec2 r) noexcept { return {-w * r.y, w * r.x}; }

inline double length(Vec2 v) noexcept {
    const double sq = v.x * v.x + v.y * v.y;
    if (sq > 1e-290 && sq < 1e290) return std::sqrt(sq);
    return sq == 0.0 ? 0.0 : std::hypot(v.x, v.y);
}
constexpr double length_sq(Vec2 v) noexcept { return dot(v, v); }

inline Vec2 normalize_or(Vec2 v, Vec2 fallback) noexcept {
    const double l = length(v);
    return (l > 1e-12 && std::isfinite(l)) ? v / l : fallback;
}

/// Unit vector for heading angle (counter-clockwise from +x).
inline Vec2 heading_vec(double angle) noexcept { return {std::cos(angle), std::sin(angle)}; }

/// Rotate v by angle (radians, counter-clockwise).
inline Vec2 rotate(Vec2 v, double angle) noexcept {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    return {c * v.x - s * v.y, s * v.x + c * v.y};
}

/// Wrap an angle to (-pi, pi].
inline double wrap_angle(double a) noexcept {
    if (a > -kPi && a <= kPi) return a;
    if (!std::isfinite(a)) return 0.0;
    if (a > kPi && a <= kPi + kTau) return a - kTau;
    if (a <= -kPi && a > -kPi - kTau) return a + kTau;
    a = std::remainder(a, kTau);  // result in [-pi, pi]
    if (a <= -kPi) a += kTau;
    return a;
}

constexpr double lerp(double a, double b, double t) noexcept { return a + (b - a) * t; }
constexpr Vec2 lerp(Vec2 a, Vec2 b, double t) noexcept { return a + (b - a) * t; }

/// Shortest-arc angle interpolation.
inline double lerp_angle(double a, double b, double t) noexcept {
    return wrap_angle(a + wrap_angle(b - a) * t);
}

inline bool is_finite(double v) noexcept { return std::isfinite(v); }
inline bool is_finite(Vec2 v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y); }

/// Move `value` toward `target` by at most `max_delta`.
constexpr double approach(double value, double target, double max_delta) noexcept {
    if (value < target) return std::min(value + max_delta, target);
    return std::max(value - max_delta, target);
}

constexpr double clamp01(double v) noexcept { return std::clamp(v, 0.0, 1.0); }
constexpr double sign_of(double v) noexcept { return v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0); }

}  // namespace drift
