#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace rx7::phys {

inline constexpr double kPi = std::numbers::pi;
inline constexpr double kTwoPi = 2.0 * std::numbers::pi;

struct Vec2 {
  double x{0.0};
  double z{0.0};

  constexpr Vec2 operator+(const Vec2& o) const noexcept { return {x + o.x, z + o.z}; }
  constexpr Vec2 operator-(const Vec2& o) const noexcept { return {x - o.x, z - o.z}; }
  constexpr Vec2 operator*(double s) const noexcept { return {x * s, z * s}; }
  constexpr Vec2 operator/(double s) const noexcept { return {x / s, z / s}; }

  constexpr Vec2& operator+=(const Vec2& o) noexcept {
    x += o.x;
    z += o.z;
    return *this;
  }
  constexpr Vec2& operator-=(const Vec2& o) noexcept {
    x -= o.x;
    z -= o.z;
    return *this;
  }
};

struct Vec3 {
  float x{0.0f};
  float y{0.0f};
  float z{0.0f};

  constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

struct Mat4 {
  // Column-major 4x4 matrix matching Metal float4x4 layout
  std::array<float, 16> m{
      1.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 1.0f, 0.0f,
      0.0f, 0.0f, 0.0f, 1.0f};
};

[[nodiscard]] inline constexpr double dot(const Vec2& a, const Vec2& b) noexcept {
  return a.x * b.x + a.z * b.z;
}

[[nodiscard]] inline double lengthSq(const Vec2& v) noexcept { return dot(v, v); }
[[nodiscard]] inline double length(const Vec2& v) noexcept { return std::sqrt(lengthSq(v)); }

[[nodiscard]] inline Vec2 normalizeOrZero(const Vec2& v) noexcept {
  const double len = length(v);
  if (len <= 1e-9) {
    return {0.0, 0.0};
  }
  return v / len;
}

// Right-handed 3D frame: +X right, +Y up, -Z forward when yaw = 0.
// Positive yaw turns counter-clockwise (left) when viewed from +Y.
[[nodiscard]] inline Vec2 forwardFromYaw(double yaw) noexcept {
  return {-std::sin(yaw), -std::cos(yaw)};
}

[[nodiscard]] inline Vec2 rightFromYaw(double yaw) noexcept {
  return {std::cos(yaw), -std::sin(yaw)};
}

[[nodiscard]] inline double wrapAngle(double angle) noexcept {
  double a = std::fmod(angle + kPi, kTwoPi);
  if (a < 0.0) {
    a += kTwoPi;
  }
  return a - kPi;
}

[[nodiscard]] inline double lerp(double a, double b, double t) noexcept {
  return a + (b - a) * t;
}

[[nodiscard]] inline double lerpAngle(double a, double b, double t) noexcept {
  return wrapAngle(a + wrapAngle(b - a) * t);
}

[[nodiscard]] inline Vec3 normalize3(const Vec3& v) noexcept {
  const float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
  if (len <= 1e-6f) {
    return {0.0f, 1.0f, 0.0f};
  }
  return {v.x / len, v.y / len, v.z / len};
}

[[nodiscard]] inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x};
}

[[nodiscard]] inline float dot3(const Vec3& a, const Vec3& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] inline Mat4 mul(const Mat4& a, const Mat4& b) noexcept {
  Mat4 out{};
  for (std::size_t col = 0; col < 4; ++col) {
    for (std::size_t row = 0; row < 4; ++row) {
      float sum = 0.0f;
      for (std::size_t k = 0; k < 4; ++k) {
        sum += a.m[k * 4 + row] * b.m[col * 4 + k];
      }
      out.m[col * 4 + row] = sum;
    }
  }
  return out;
}

[[nodiscard]] inline Mat4 translate(float x, float y, float z) noexcept {
  Mat4 r{};
  r.m[12] = x;
  r.m[13] = y;
  r.m[14] = z;
  return r;
}

[[nodiscard]] inline Mat4 rotateX(float rad) noexcept {
  const float c = std::cos(rad);
  const float s = std::sin(rad);
  Mat4 r{};
  r.m[5] = c;
  r.m[6] = s;
  r.m[9] = -s;
  r.m[10] = c;
  return r;
}

[[nodiscard]] inline Mat4 rotateY(float rad) noexcept {
  const float c = std::cos(rad);
  const float s = std::sin(rad);
  Mat4 r{};
  r.m[0] = c;
  r.m[2] = -s;
  r.m[8] = s;
  r.m[10] = c;
  return r;
}

[[nodiscard]] inline Mat4 rotateZ(float rad) noexcept {
  const float c = std::cos(rad);
  const float s = std::sin(rad);
  Mat4 r{};
  r.m[0] = c;
  r.m[1] = s;
  r.m[4] = -s;
  r.m[5] = c;
  return r;
}

[[nodiscard]] inline Mat4 lookAtRH(const Vec3& eye, const Vec3& target, const Vec3& up) noexcept {
  const Vec3 f = normalize3(target - eye);
  const Vec3 s = normalize3(cross3(f, up));
  const Vec3 u = cross3(s, f);

  Mat4 r{};
  r.m[0] = s.x;
  r.m[4] = s.y;
  r.m[8] = s.z;
  r.m[12] = -dot3(s, eye);

  r.m[1] = u.x;
  r.m[5] = u.y;
  r.m[9] = u.z;
  r.m[13] = -dot3(u, eye);

  r.m[2] = -f.x;
  r.m[6] = -f.y;
  r.m[10] = -f.z;
  r.m[14] = dot3(f, eye);

  r.m[3] = 0.0f;
  r.m[7] = 0.0f;
  r.m[11] = 0.0f;
  r.m[15] = 1.0f;
  return r;
}

// Right-handed Metal perspective matrix mapping view Z in [-near, -far] to NDC [0, 1]
[[nodiscard]] inline Mat4 perspectiveMetalRH(float fovYRad, float aspect, float zNear, float zFar) noexcept {
  const float f = 1.0f / std::tan(fovYRad * 0.5f);
  const float invRange = 1.0f / (zNear - zFar);
  Mat4 r{};
  r.m.fill(0.0f);
  r.m[0] = f / std::max(0.1f, aspect);
  r.m[5] = f;
  r.m[10] = zFar * invRange;
  r.m[11] = -1.0f;
  r.m[14] = (zNear * zFar) * invRange;
  return r;
}

}  // namespace rx7::phys
