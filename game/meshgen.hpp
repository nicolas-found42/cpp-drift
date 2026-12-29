// meshgen.hpp — geometry: the baked RX-7 wireframe, procedural wheels, the garage, decals.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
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

/// Shared pop-up headlight hinge pivot in car-local metres (+X forward, +Y up, +/-Z right/left):
/// internal bucket pivot beneath the sloping fender skin so the lower bezel and painted side
/// cheeks stay seated inside the fixed pocket across the full swing (0 -> kHeadlightOpenRad)
/// instead of lifting into mid-air above the cutout rim.
inline constexpr float kHeadlightHingeX = 1.5780f;
inline constexpr float kHeadlightHingeY = 0.6240f;
inline constexpr float kHeadlightHingeZ = 0.5933f;
inline constexpr float kHeadlightOpenRad = 0.855f;

/// Visual body ride-height lift and chassis pitch/roll limits (car-local metres / radians).
/// Physics stays unchanged; lifting the donor '95 shell by 38 mm restores stock 1995 FD3S roof
/// height (1.229 m vs 1.230 m factory spec) and fender-arch clearance while leaving car-local
/// shader coordinates (`fd3s_car_ao`, lamps, badges) untouched.
inline constexpr float kCarRideHeightOffset = 0.038f;
inline constexpr float kCarRollPivotY = 0.45f;
inline constexpr float kCarPitchGain = 0.0022f;
inline constexpr float kCarMaxVisualPitch = 0.022f;
inline constexpr float kCarRollGain = 0.0030f;
inline constexpr float kCarMaxVisualRoll = 0.030f;

/// Visual wheel dimensions and half-tracks (m), calibrated to the 1995 FD3S exterior corpus so
/// steered front tires and loaded rears clear the rolled fender lips at full lock and dive/roll.
inline constexpr float kVisualWheelRadius = 0.314f;
inline constexpr float kFrontTireWidth = 0.225f;
inline constexpr float kRearTireWidth = 0.245f;
inline constexpr float kFrontWheelTrackHalf = 0.702f;
inline constexpr float kRearWheelTrackHalf = 0.715f;

/// Visual car-body transform: ground frame + factory ride-height lift + cosmetic pitch/roll.
inline M4 car_body_transform(const drift::CarState& car, const M4& ground) {
    const float pitch = std::clamp(static_cast<float>(car.accel_long) * kCarPitchGain,
                                   -kCarMaxVisualPitch, kCarMaxVisualPitch);
    const float roll = std::clamp(static_cast<float>(car.accel_lat) * kCarRollGain,
                                  -kCarMaxVisualRoll, kCarMaxVisualRoll);
    return ground * translate({0.0f, kCarRollPivotY + kCarRideHeightOffset, 0.0f}) *
           rotate_x(roll) * rotate_z(pitch) * translate({0.0f, -kCarRollPivotY, 0.0f});
}

/// Visual wheel hub centre in ground-relative car-local coordinates (+X forward, +Y up, +Z right).
inline V3 visual_wheel_hub(const drift::VehicleParams& vp, std::size_t wheel_index) {
    const drift::Vec2 o = vp.wheel_offset(wheel_index);
    const float half_track = wheel_index < 2 ? kFrontWheelTrackHalf : kRearWheelTrackHalf;
    const float side = (wheel_index % 2 == 1) ? 1.0f : -1.0f;
    return {static_cast<float>(o.x), kVisualWheelRadius, side * half_track};
}

/// Extents of the baked body along X (baked::kBoundsMax[0], kBoundsMin[0]): nose and tail tips.
inline constexpr float kCarNoseX = 2.0070f;
inline constexpr float kCarTailX = -2.2370f;
/// The baked exhaust mouths (baked::kExhaustTips), car frame, metres: x, y, z each.
inline constexpr float kExhaustTips[][3] = {{-2.0974f, 0.2864f, 0.4458f}, {-2.0819f, 0.2864f, 0.5413f}};
inline constexpr int kExhaustTipCount = 2;

struct Color {
    float r, g, b;
};

/// Heights (m) of everything laid flat on the floor, bottom to top. Each layer sits at least
/// 0.5 mm above the one below, which reverse-Z float depth resolves out past 200 m.
namespace layer {
inline constexpr float kFloor = 0.0f;
inline constexpr float kTrenchGrate = 0.004f;  ///< flush drainage grates
inline constexpr float kPaintWhite = 0.006f;
inline constexpr float kPaintYellow = 0.0075f;
inline constexpr float kWheelStop = 0.008f;     ///< painted wheel-stop bars in the bays
inline constexpr float kPaintRed = 0.009f;
inline constexpr float kLegend = 0.0105f;       ///< arrows and painted words
inline constexpr float kSkid = 0.013f;          ///< tyre marks, over all the paint
/// The stack in order, for tests.
inline constexpr float kStack[] = {kFloor,     kTrenchGrate, kPaintWhite, kPaintYellow,
                                   kWheelStop, kPaintRed,    kLegend,     kSkid};
}  // namespace layer

/// Linear tint of the light a fixture casts: cool ~4600K fluorescent, warm ~3500K LED, pink neon.
inline Color light_rgb(drift::LightTone tone) {
    switch (tone) {
        case drift::LightTone::Warm: return {1.00f, 0.90f, 0.76f};
        case drift::LightTone::Neon: return {1.00f, 0.30f, 0.58f};
        default: return {0.92f, 0.98f, 1.00f};
    }
}
/// Vertex colour of the glowing tube, lens or neon of a fixture of that tone.
inline Color lamp_rgb(drift::LightTone tone) {
    switch (tone) {
        case drift::LightTone::Warm: return {0.95f, 0.86f, 0.70f};
        case drift::LightTone::Neon: return {1.00f, 0.32f, 0.62f};
        default: return {0.94f, 0.99f, 1.00f};
    }
}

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

struct IndexedMesh {
    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices;
};

/// Indexed variants of the baked car meshes: identical triangles and winding to the flat builders
/// below, keeping the baked vertex sharing (~4.3x fewer vertex shader invocations and GPU bytes).
IndexedMesh build_car_body_indexed(const drift::VehicleParams& p);
IndexedMesh build_car_glass_indexed(const drift::VehicleParams& p);
IndexedMesh build_headlight_pod_indexed(bool right_side);

struct MeshSlice {
    std::uint32_t first{0};
    std::uint32_t count{0};
};

struct TowerDrawLayout {
    static constexpr int kMaxFloors = drift::ParkingTower::kFloorCount;
    static constexpr int kMaxRamps = drift::ParkingTower::kFloorCount - 1;
    std::array<MeshSlice, kMaxFloors> floors{};
    std::array<float, kMaxFloors> floor_base_z{};
    std::array<bool, kMaxFloors> floor_open_sides{};
    std::array<MeshSlice, kMaxRamps> ramps{};
    MeshSlice skyline{};
    bool is_tower{false};

    std::size_t visible_slices(const float cam_pos[4], std::uint32_t total_verts,
                               std::array<MeshSlice, 16>& out) const noexcept;
};

struct TowerMesh {
    std::vector<Vertex> verts;
    TowerDrawLayout layout{};
};

/// The level's static world along with per-floor/ramp/skyline draw slices for exact visibility culling.
TowerMesh build_garage_layout(const drift::Garage& g);
/// The level's static world; builds the entire 7-story connected tower when `g.parking_tower() != nullptr`,
/// or a single flat floor when `g.parking_tower() == nullptr`.
std::vector<Vertex> build_garage(const drift::Garage& g);
/// Builds a single floor's geometry at its `g.base_z` elevation (used by build_tower and tests).
std::vector<Vertex> build_single_floor(const drift::Garage& g);
/// Builds the entire 7-story vertically connected parking tower, ramps, portals, and skyline.
std::vector<Vertex> build_tower(const drift::ParkingTower& tower);
/// The open roof deck: parapets, lamp posts, median planters, paint, skyline and night sky.
std::vector<Vertex> build_open_deck(const drift::Garage& g);
/// The baked RX-7 wireframe (car_mesh_data.hpp): shell, lamps, bumpers,
/// interior, suspension, everything but glass, the pop-up pods, rims and tyres.
std::vector<Vertex> build_car_body(const drift::VehicleParams& p);
/// The baked window panes; colour channels carry frit distance, hatch and windshield flags.
std::vector<Vertex> build_car_glass(const drift::VehicleParams& p);
/// Baked pop-up pod in hinge-local space (hinge at origin, rotates around +Z); left is the
/// mirror of the right-hand pod.
std::vector<Vertex> build_headlight_pod(bool right_side);
/// Shader declarations of the measured lamp circles and lens.
std::string car_shape_shader_constants(bool glsl);
/// Wheel centred at the origin, axle along Z; the rim face points to +Z if outer_positive_z.
std::vector<Vertex> build_wheel(float radius, float width, bool outer_positive_z);
/// Non-spinning Spirit R brake caliper in hub-local space (steers with wheel, does not spin).
std::vector<Vertex> build_brake_caliper(bool outer_positive_z, bool front);
/// Soft multi-lobe underbody + 4-tire contact shadow (uv packed into vertex colour).
std::vector<Vertex> build_shadow_quad(float half_len, float half_wid);

}  // namespace gfx
