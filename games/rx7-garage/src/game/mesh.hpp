#pragma once
#include "sim/garage.hpp"
#include <cstdint>
#include <vector>

namespace gfx {

struct Vertex {
  float p[3];
  float n[3];
  float c[3];
  float emissive;
  float alpha;
};
static_assert(sizeof(Vertex) == 44);

struct MeshData {
  std::vector<Vertex> verts;
  std::vector<uint32_t> idx;
};

struct V3 { float x, y, z; };
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline V3 cross(V3 a, V3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline V3 norm(V3 a) {
  float l = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
  return l > 1e-9f ? a * (1.0f / l) : V3{0, 1, 0};
}

// Quad with guaranteed outward normal (winding auto-corrected).
void addQuad(MeshData& m, V3 a, V3 b, V3 c, V3 d, V3 outward, V3 col,
             float emissive = 0.0f, float alpha = 1.0f);
void addBox(MeshData& m, V3 center, V3 half, V3 col, float emissive = 0.0f);
void addCylinderX(MeshData& m, V3 center, float radius, float halfW, int seg, V3 col);
void addDisc(MeshData& m, V3 center, V3 normal, float radius, int seg, V3 col,
             float emissive = 0.0f, bool spokeShade = false);
// Text as quads on an arbitrary plane: origin + u*col + v*row.
void addText3D(MeshData& m, const char* text, V3 origin, V3 u, V3 v, float px,
               V3 col, float emissive = 0.0f);
void smoothNormals(MeshData& m, std::size_t firstVert, std::size_t endVert);

MeshData buildCarBody();   // RX-7 FD loft + details (model space: +Z fwd, +X right)
MeshData buildCarGlow();   // headlights + quad round taillights (emissive)
MeshData buildWheel();     // tire + rim, axis along X
MeshData buildGarage(const sim::Garage& g);
MeshData buildUnitQuad();  // blob shadow, y = 0.008

// Ceiling fixture grid shared by geometry and the light array.
inline constexpr float kLightX[4] = {-15.0f, -5.0f, 5.0f, 15.0f};
inline constexpr float kLightY[3] = {-8.0f, 0.0f, 8.0f};

} // namespace gfx
