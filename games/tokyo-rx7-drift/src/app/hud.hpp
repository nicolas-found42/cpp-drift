#pragma once

#include "physics/vehicle.hpp"

#include <vector>

namespace rx7::app {

struct Vertex2D {
  float pos[2]{0.0f, 0.0f};
  float color[4]{1.0f, 1.0f, 1.0f, 1.0f};
};

static_assert(sizeof(Vertex2D) == 24, "Vertex2D must match Metal VertexDescriptor stride");

struct HudTelemetry {
  rx7::phys::VehicleState vehicle{};
  bool muted{false};
  float fps{60.0f};
};

void buildHudGeometry(std::vector<Vertex2D>& out,
                      const HudTelemetry& hud,
                      int logicalWidth,
                      int logicalHeight);

}  // namespace rx7::app
