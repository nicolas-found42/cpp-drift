#pragma once

#include "renderer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace drift::gfx {
struct V3 { float x{}; float y{}; float z{}; };
struct V4 { float x{}; float y{}; float z{}; float w{1.0F}; };
using Color = V4;
V3 operator+(V3 a, V3 b);
V3 operator-(V3 a, V3 b);
V3 operator*(V3 value, float scale);
float dot3(V3 a, V3 b);
V3 cross(V3 a, V3 b);
V3 normalize(V3 value);

struct alignas(16) Mat4 { std::array<float, 16> values{}; };
Mat4 identity();
Mat4 operator*(const Mat4& a, const Mat4& b);
Mat4 translation(V3 position);
Mat4 rotationX(float angle);
Mat4 rotationY(float angle);
Mat4 rotationZ(float angle);
// Left-handed view space matches physics: +X right, +Y up, +Z forward.
// Depth still uses Metal's zero-to-one clip range.
Mat4 perspective(float fieldOfView, float aspect, float nearPlane, float farPlane);
Mat4 lookAt(V3 eye, V3 target, V3 up);
Mat4 orthographic(float width, float height);
V3 transformPoint(const Mat4& matrix, V3 value);
V3 transformDirection(const Mat4& matrix, V3 value);

// Four float4 fields match the embedded MSL Vertex exactly, without packed alignment.
struct alignas(16) Vertex { V4 position; V4 normal; Color color; V4 material; };
static_assert(sizeof(Vertex) == 64);
static_assert(sizeof(Mat4) == 64);
using Mesh = std::vector<Vertex>;

void triangle(Mesh& mesh, V3 a, V3 b, V3 c, Color color,
              float roughness = 0.8F, float emission = 0.0F, float kind = 0.0F);
void quad(Mesh& mesh, V3 a, V3 b, V3 c, V3 d, Color color,
          float roughness = 0.8F, float emission = 0.0F, float kind = 0.0F);
void box(Mesh& mesh, V3 center, V3 extent, Color color,
         float roughness = 0.8F, float emission = 0.0F);
void transformedAppend(Mesh& destination, const Mesh& source, const Mat4& transform);
void worldText(Mesh& mesh, std::string_view text, V3 origin, V3 pixelRight,
               V3 pixelDown, Color color, float emission = 0.0F);
Mesh makeGarageMesh(const Garage& garage);
Mesh makeCarMesh();
Mesh makeWheelMesh();
Mesh makeCarShadow();
Mesh makeHud(const RenderFrame& frame, float width, float height, int cameraMode);
} // namespace drift::gfx
