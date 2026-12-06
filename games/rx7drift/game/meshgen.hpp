// meshgen.hpp — procedural geometry: FD3S RX-7 body and wheels, the garage, decals.
#pragma once

#include <string>
#include <vector>

#include "drift/garage.hpp"
#include "drift/vehicle.hpp"
#include "mathx.hpp"

namespace gfx {

/// Matches `struct Vertex` in the embedded MSL (3 x packed_float3 + float = 40 bytes).
struct Vertex {
    float px, py, pz;
    float nx, ny, nz;
    float r, g, b;
    float mat;
};
static_assert(sizeof(Vertex) == 40, "Vertex layout must match the MSL struct");

/// Material ids interpreted by the fragment shader.
namespace mat {
inline constexpr float Matte = 0.0f;
inline constexpr float Concrete = 1.0f;
inline constexpr float Hazard = 2.0f;
inline constexpr float Emissive = 3.0f;
inline constexpr float Paint = 4.0f;
inline constexpr float Glass = 5.0f;
inline constexpr float Rubber = 6.0f;
inline constexpr float Metal = 7.0f;
inline constexpr float Taillight = 8.0f;
inline constexpr float FloorPaint = 9.0f;
inline constexpr float Skid = 10.0f;
inline constexpr float Shadow = 11.0f;
inline constexpr float Smoke = 12.0f;
inline constexpr float Flicker = 13.0f;
inline constexpr float Trim = 14.0f;
inline constexpr float GlossTrim = 15.0f;
inline constexpr float ReverseLamp = 16.0f;
inline constexpr float Chmsl = 17.0f;
inline constexpr float HeadLamp = 18.0f;
inline constexpr float TrenchGrate = 19.0f;
inline constexpr float Caliper = 20.0f;
inline constexpr float Flame = 21.0f;
inline constexpr float BrakeRotor = 22.0f;
inline constexpr float Chrome = 23.0f;
inline constexpr float ReflectorAmber = 24.0f;
inline constexpr float LampGlass = 25.0f;
}  // namespace mat

/// Shared pop-up headlight hinge pivot in car-local metres (+X forward, +Y up, +/-Z right/left).
inline constexpr float kHeadlightHingeX = 1.44f;
inline constexpr float kHeadlightHingeY = 0.728f;
inline constexpr float kHeadlightHingeZ = 0.535f;
inline constexpr float kHeadlightOpenRad = 0.60f;

/// FD3S overhangs: the body is designed on a symmetric +/-2.1425 m grid, then remapped
/// lengthwise so it reaches 0.815 m ahead of the front axle and 1.045 m behind the rear axle
/// (docs/rx7-fd3s-reference-images.md, Q5: a near-orthographic side photo scaled by the
/// 2425 mm wheelbase, with three game models agreeing within 40 mm). Between the start points the map is the identity, so the
/// wheel arches, doors and scoop keep their design positions; past them it eases over
/// kOverhangBlend into a constant scale.
inline constexpr float kDesignTip = 2.1425f;
inline constexpr float kAxleX = 1.2125f;
inline constexpr float kOverhangFront = 0.815f;
inline constexpr float kOverhangRear = 1.045f;
inline constexpr float kOverhangFrontStart = 1.68f;
inline constexpr float kOverhangRearStart = 1.74f;  ///< magnitude; applies at x < -1.74
inline constexpr float kOverhangBlend = 0.12f;
inline constexpr float kOverhangFrontScale =
    (kAxleX + kOverhangFront - kOverhangFrontStart - 0.5f * kOverhangBlend) /
    (kDesignTip - kOverhangFrontStart - 0.5f * kOverhangBlend);
inline constexpr float kOverhangRearScale =
    (kAxleX + kOverhangRear - kOverhangRearStart - 0.5f * kOverhangBlend) /
    (kDesignTip - kOverhangRearStart - 0.5f * kOverhangBlend);

/// Design-grid x -> car-local x (see kOverhangFront).
float overhang_x(float x_design);
/// d(overhang_x)/dx at a design-grid x.
float overhang_slope(float x_design);
/// Car-local x -> design-grid x: the inverse of overhang_x.
float overhang_design_x(float x_local);
/// Shape correction measured from a scan-based FD3S model (gfx::fit in car_fit_field.hpp):
/// car-local position after the overhang remap -> final body position. Scales z by a table
/// over (x, y), then lifts y by a table over (x, |z|) that fades in between y 0.58 and 0.80.
V3 body_fit(V3 p);
/// Inverse of body_fit.
V3 body_fit_inverse(V3 p);
/// MSL declarations of the overhang constants and body-fit tables, prepended to kShaderSource.
std::string car_shape_msl_constants();

struct Color {
    float r, g, b;
};

class MeshBuilder {
public:
    std::vector<Vertex> verts;

    void vertex(V3 p, V3 n, Color c, float m);
    void tri(V3 a, V3 b, V3 c, V3 n, Color col, float m);
    void tri_auto(V3 a, V3 b, V3 c, Color col, float m);
    /// a, b, c, d in counter-clockwise order seen from the front; flat-shaded.
    void quad(V3 a, V3 b, V3 c, V3 d, Color col, float m);
    /// Axis-aligned box in the frame `xf` (half extents along local axes).
    void box(V3 center, V3 half, Color col, float m, const M4& xf = M4{});
    /// Filled disc facing `normal`; `u` is any in-plane unit vector.
    void disc(V3 center, V3 normal, V3 u, float radius, int segments, Color col, float m);
    void annulus(V3 center, V3 normal, V3 u, float r0, float r1, int segments, Color col, float m);
    /// Open tube around `axis` (unit) from center-half_len*axis to center+half_len*axis.
    void tube(V3 center, V3 axis, V3 u, float radius, float half_len, int segments, Color col,
              float m);
    /// Pixel-font text in a plane: `right`/`up` unit vectors, `px` = metres per font pixel.
    /// Returns the width in metres.
    float text(const char* s, V3 origin, V3 right, V3 up, float px, Color col, float m);
};

std::vector<Vertex> build_garage(const drift::Garage& g);
std::vector<Vertex> build_car_body(const drift::VehicleParams& p);
/// Translucent Fresnel-tinted windshield, side windows, and sweeping fastback rear hatch.
std::vector<Vertex> build_car_glass(const drift::VehicleParams& p);
/// Retractable pop-up headlight pod in hinge-local space (hinge at origin, rotates around +Z).
std::vector<Vertex> build_headlight_pod(bool right_side);
/// Wheel centred at the origin, axle along Z; the rim face points to +Z if outer_positive_z.
std::vector<Vertex> build_wheel(float radius, float width, bool outer_positive_z);
/// Non-spinning Spirit R brake caliper in hub-local space (steers with wheel, does not spin).
std::vector<Vertex> build_brake_caliper(bool outer_positive_z, bool front);
/// Soft multi-lobe underbody + 4-tire contact shadow (uv packed into vertex colour).
std::vector<Vertex> build_shadow_quad(float half_len, float half_wid);

}  // namespace gfx
