// mathx.hpp — float vector/matrix helpers for rendering (column-major, matches MSL float4x4).
#pragma once

#include <algorithm>
#include <cmath>

namespace gfx {

struct V3 {
    float x{0}, y{0}, z{0};
    constexpr V3 operator+(V3 o) const { return {x + o.x, y + o.y, z + o.z}; }
    constexpr V3 operator-(V3 o) const { return {x - o.x, y - o.y, z - o.z}; }
    constexpr V3 operator*(float s) const { return {x * s, y * s, z * s}; }
    constexpr V3 operator-() const { return {-x, -y, -z}; }
    constexpr V3& operator+=(V3 o) { x += o.x; y += o.y; z += o.z; return *this; }
};

constexpr float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
constexpr V3 cross(V3 a, V3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(V3 v) { return std::sqrt(dot(v, v)); }
inline V3 normalize(V3 v) {
    const float l = length(v);
    return l > 1e-8f ? v * (1.0f / l) : V3{0, 1, 0};
}
constexpr V3 lerp(V3 a, V3 b, float t) { return a + (b - a) * t; }

/// Column-major 4x4: m[col * 4 + row].
struct M4 {
    float m[16]{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

    static M4 identity() { return {}; }
    float& at(int row, int col) { return m[col * 4 + row]; }
    float at(int row, int col) const { return m[col * 4 + row]; }

    M4 operator*(const M4& b) const {
        M4 r;
        for (int c = 0; c < 4; ++c) {
            for (int rr = 0; rr < 4; ++rr) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) s += at(rr, k) * b.at(k, c);
                r.at(rr, c) = s;
            }
        }
        return r;
    }
    V3 transform_point(V3 p) const {
        return {at(0, 0) * p.x + at(0, 1) * p.y + at(0, 2) * p.z + at(0, 3),
                at(1, 0) * p.x + at(1, 1) * p.y + at(1, 2) * p.z + at(1, 3),
                at(2, 0) * p.x + at(2, 1) * p.y + at(2, 2) * p.z + at(2, 3)};
    }
    V3 transform_dir(V3 d) const {
        return {at(0, 0) * d.x + at(0, 1) * d.y + at(0, 2) * d.z,
                at(1, 0) * d.x + at(1, 1) * d.y + at(1, 2) * d.z,
                at(2, 0) * d.x + at(2, 1) * d.y + at(2, 2) * d.z};
    }
};

inline M4 translate(V3 t) {
    M4 r;
    r.at(0, 3) = t.x;
    r.at(1, 3) = t.y;
    r.at(2, 3) = t.z;
    return r;
}
inline M4 rotate_x(float a) {
    M4 r;
    const float c = std::cos(a), s = std::sin(a);
    r.at(1, 1) = c; r.at(1, 2) = -s;
    r.at(2, 1) = s; r.at(2, 2) = c;
    return r;
}
inline M4 rotate_y(float a) {
    M4 r;
    const float c = std::cos(a), s = std::sin(a);
    r.at(0, 0) = c;  r.at(0, 2) = s;
    r.at(2, 0) = -s; r.at(2, 2) = c;
    return r;
}
inline M4 rotate_z(float a) {
    M4 r;
    const float c = std::cos(a), s = std::sin(a);
    r.at(0, 0) = c; r.at(0, 1) = -s;
    r.at(1, 0) = s; r.at(1, 1) = c;
    return r;
}

/// Right-handed view matrix (camera looks down -Z).
inline M4 look_at(V3 eye, V3 target, V3 up) {
    const V3 f = normalize(target - eye);
    const V3 s = normalize(cross(f, up));
    const V3 u = cross(s, f);
    M4 r;
    r.at(0, 0) = s.x;  r.at(0, 1) = s.y;  r.at(0, 2) = s.z;  r.at(0, 3) = -dot(s, eye);
    r.at(1, 0) = u.x;  r.at(1, 1) = u.y;  r.at(1, 2) = u.z;  r.at(1, 3) = -dot(u, eye);
    r.at(2, 0) = -f.x; r.at(2, 1) = -f.y; r.at(2, 2) = -f.z; r.at(2, 3) = dot(f, eye);
    return r;
}

/// Infinite-far, reverse-Z perspective for Metal's [0, 1] clip depth: near -> 1, infinity -> 0.
/// Paired with a Depth32Float buffer cleared to 0 and CompareFunctionGreater this gives
/// near-uniform depth precision, which is what keeps floor paint and decals from z-fighting.
inline M4 perspective_reverse_z(float fovy, float aspect, float znear) {
    const float f = 1.0f / std::tan(0.5f * fovy);
    M4 r;
    r.m[0] = f / aspect;
    r.m[5] = f;
    r.m[10] = 0.0f;
    r.at(2, 3) = znear;  // z_clip = near
    r.at(3, 2) = -1.0f;  // w_clip = -z_view
    r.at(3, 3) = 0.0f;
    return r;
}

inline constexpr float kSceneNearPlane = 0.05f;

/// Keep a wide enough view in portrait and make room for instruments in short windows.
/// Use logical height for the upward shift so moving a window between displays does not reframe it.
inline M4 scene_projection(float fov, float aspect, float logical_height) {
    const float portrait_fov = 2.0f * std::atan(std::tan(0.55f) / aspect);
    M4 projection = perspective_reverse_z(std::max(fov, portrait_fov), aspect, kSceneNearPlane);
    projection.at(1, 2) -= 0.24f * std::clamp((500.0f - logical_height) / 140.0f, 0.0f, 1.0f);
    return projection;
}

/// Physics plane (x, y) with z up  ->  render space (X, Y, Z) = (x, height, -y), Y up.
inline V3 from_plan(double x, double y, float height) {
    return {static_cast<float>(x), height, static_cast<float>(-y)};
}

}  // namespace gfx
