#pragma once
#include <cmath>
#include <numbers>

namespace sim {

inline constexpr float kPi = std::numbers::pi_v<float>;
inline constexpr float kGravity = 9.81f;

struct Vec2 {
  float x = 0.0f, y = 0.0f;
};

inline Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator-(Vec2 a) { return {-a.x, -a.y}; }
inline Vec2 operator*(Vec2 a, float s) { return {a.x * s, a.y * s}; }
inline Vec2 operator*(float s, Vec2 a) { return a * s; }
inline Vec2 operator/(Vec2 a, float s) { return {a.x / s, a.y / s}; }
inline Vec2& operator+=(Vec2& a, Vec2 b) { a = a + b; return a; }
inline Vec2& operator-=(Vec2& a, Vec2 b) { a = a - b; return a; }
inline float dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
inline float cross(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
inline Vec2 perp(Vec2 a) { return {-a.y, a.x}; } // +90 deg (CCW)
inline float len(Vec2 a) { return std::sqrt(dot(a, a)); }
inline Vec2 normalized(Vec2 a) {
  float l = len(a);
  return l > 1e-9f ? a / l : Vec2{1.0f, 0.0f};
}
inline Vec2 rotated(Vec2 v, float ang) {
  float c = std::cos(ang), s = std::sin(ang);
  return {v.x * c - v.y * s, v.x * s + v.y * c};
}
inline float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline float lerpAngle(float a, float b, float t) {
  return a + std::remainder(b - a, 2.0f * kPi) * t;
}
inline Vec2 lerp(Vec2 a, Vec2 b, float t) {
  return {lerpf(a.x, b.x, t), lerpf(a.y, b.y, t)};
}

} // namespace sim
