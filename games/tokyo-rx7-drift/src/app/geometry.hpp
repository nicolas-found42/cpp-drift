#pragma once

#include "physics/garage_map.hpp"

#include <cstdint>
#include <vector>

namespace rx7::app {

struct Vertex3D {
  float pos[3]{0.0f, 0.0f, 0.0f};
  float normal[3]{0.0f, 1.0f, 0.0f};
  float color[4]{1.0f, 1.0f, 1.0f, 0.0f};  // rgb + materialTag
};

static_assert(sizeof(Vertex3D) == 40, "Vertex3D must match Metal VertexDescriptor stride");

struct ProceduralMeshes {
  std::vector<Vertex3D> garageSolid{};
  std::vector<Vertex3D> garageMarkings{};  // Elevated at y=0.015m with depth bias to prevent z-fighting
  std::vector<Vertex3D> rx7Body{};
  std::vector<Vertex3D> rx7BrakeLights{};
  std::vector<Vertex3D> wheel{};
};

[[nodiscard]] ProceduralMeshes buildAllProceduralMeshes(const rx7::phys::GarageMap& map);

}  // namespace rx7::app
