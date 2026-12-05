#pragma once

#include <algorithm>
#include <cmath>

namespace rx7 {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717959647692f;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kRadToDeg = 180.0f / kPi;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
    Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
    Vec2& operator-=(const Vec2& o) { x -= o.x; y -= o.y; return *this; }
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float Dot(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
inline float LengthSq(const Vec2& v) { return v.x * v.x + v.y * v.y; }
inline float Length(const Vec2& v) { return std::sqrt(LengthSq(v)); }

inline Vec2 Normalize(const Vec2& v) {
    float len = Length(v);
    if (len < 1e-6f) return {0.0f, 0.0f};
    return {v.x / len, v.y / len};
}

inline float Clamp(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline float Lerp(float a, float b, float t) {
    return a + (b - a) * t;
}

inline float MoveToward(float current, float target, float maxDelta) {
    if (std::fabs(target - current) <= maxDelta) return target;
    return current + (target > current ? maxDelta : -maxDelta);
}

inline float WrapAngle(float rad) {
    while (rad > kPi) rad -= kTwoPi;
    while (rad < -kPi) rad += kTwoPi;
    return rad;
}

} // namespace rx7

