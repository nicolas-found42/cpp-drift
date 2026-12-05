#pragma once

#include "renderer.hpp"

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

namespace drift::visual {

struct V3 { float x{}, y{}, z{}; };
struct Color { float r{}, g{}, b{}, a{1.0F}; };

// Deliberately scalar arrays: the C++ and MSL vertex layouts are both 48 bytes.
struct Vertex {
    float position[3]{};
    float normal[3]{};
    float color[4]{};
    float surface[2]{}; // roughness, emissive contribution
};
static_assert(sizeof(Vertex) == 48U);
using Mesh = std::vector<Vertex>;
using Matrix = std::array<float, 16>;

[[nodiscard]] V3 operator+(V3 a, V3 b);
[[nodiscard]] V3 operator-(V3 a, V3 b);
[[nodiscard]] V3 operator*(V3 a, float scale);
[[nodiscard]] float dot(V3 a, V3 b);
[[nodiscard]] V3 cross(V3 a, V3 b);
[[nodiscard]] V3 normalized(V3 value);
[[nodiscard]] Matrix multiply(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix perspective(float verticalFov, float aspect, float nearPlane, float farPlane);
[[nodiscard]] Matrix lookAt(V3 eye, V3 target);
struct CameraPose { V3 eye, target; };
[[nodiscard]] CameraPose desiredCameraPose(const VehicleState& state, const Garage& garage, int cameraMode);
[[nodiscard]] Matrix sceneProjection(int pixelWidth, int pixelHeight, int logicalHeight);

void quad(Mesh& mesh, V3 a, V3 b, V3 c, V3 d, Color color,
          float roughness = 0.8F, float emission = 0.0F);
void box(Mesh& mesh, V3 center, V3 size, Color color,
         float roughness = 0.8F, float emission = 0.0F);
[[nodiscard]] Mesh makeGarageMesh(const Garage& garage);
[[nodiscard]] Mesh makeCarMesh(const VehicleState& state, const Controls& controls);

struct Rect {
    float x{}, y{}, width{}, height{};
    [[nodiscard]] bool contains(float pointX, float pointY) const;
};
struct HudButton { Rect rect; UiAction action{UiAction::None}; };
struct HudLayout {
    int width{}, height{};
    bool compact{};
    float scale{1.0F};
    Rect header, speed, help;
    std::array<HudButton, 4> buttons{};
};
[[nodiscard]] HudLayout makeHudLayout(int logicalWidth, int logicalHeight);
[[nodiscard]] Mesh makeHudMesh(const HudLayout& layout, const VehicleState& state,
                               const Controls& controls, const FrameInfo& frame);
[[nodiscard]] UiAction hitTest(const HudLayout& layout, int logicalX, int logicalY);

} // namespace drift::visual
