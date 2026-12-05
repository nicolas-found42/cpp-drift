#pragma once
#include "math.hpp"
#include "vehicle.hpp"
#include <vector>

namespace sim {

struct Pillar {
  Vec2 c;
  float half = 0.35f; // axis-aligned square half-extent
};

struct Obb {
  Vec2 c, ax, ay, half;
};

// SAT overlap between oriented car box and axis-aligned pillar.
// On hit, writes unit MTV normal (pillar -> car) and penetration depth.
bool satOverlap(const Obb& obb, const Pillar& p, Vec2* normal, float* depth);

// Slab segment-vs-AABB; tHit in [0,1] on hit (0 if start inside).
bool segmentAabb(Vec2 a, Vec2 b, Vec2 bmin, Vec2 bmax, float* tHit);

Obb carObb(const Vehicle& v);

struct Garage {
  float hx = 21.0f; // interior half extents (m); 42 x 26 m level
  float hz = 13.0f;
  std::vector<Pillar> pillars;
  Vec2 spawn{-16.0f, 0.0f};
  float spawnYaw = 0.0f;

  Garage();
  // Swept broadphase + SAT MTV + wall half-planes; mutates vehicle, returns
  // peak impulse magnitude (N*s) for audio/HUD feedback.
  float collide(Vehicle& v) const;
};

} // namespace sim
