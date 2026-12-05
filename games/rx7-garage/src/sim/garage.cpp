#include "sim/garage.hpp"
#include <algorithm>
#include <cmath>

namespace sim {

Garage::Garage() {
  for (float x : {-14.0f, -7.0f, 0.0f, 7.0f, 14.0f})
    for (float y : {-6.5f, 6.5f}) pillars.push_back({{x, y}, 0.35f});
}

Obb carObb(const Vehicle& v) {
  Vec2 f{std::cos(v.yaw()), std::sin(v.yaw())};
  return {v.pos(), f, {-f.y, f.x}, {v.params().halfLength, v.params().halfWidth}};
}

bool satOverlap(const Obb& o, const Pillar& p, Vec2* normal, float* depth) {
  const std::array<Vec2, 4> axes{o.ax, o.ay, {1.0f, 0.0f}, {0.0f, 1.0f}};
  float best = 1e30f;
  Vec2 bestAxis{1.0f, 0.0f};
  for (Vec2 axis : axes) {
    float c1 = dot(o.c, axis);
    float r1 = o.half.x * std::abs(dot(o.ax, axis)) + o.half.y * std::abs(dot(o.ay, axis));
    float c2 = dot(p.c, axis);
    float r2 = p.half * (std::abs(axis.x) + std::abs(axis.y));
    // The travel to separate also covers one projection containing the other.
    float overlap = r1 + r2 - std::abs(c1 - c2);
    if (overlap <= 0.0f) return false;
    if (overlap < best) { best = overlap; bestAxis = axis; }
  }
  Vec2 n = bestAxis;
  if (dot(o.c - p.c, n) < 0.0f) n = -n;
  if (normal) *normal = n;
  if (depth) *depth = best;
  return true;
}

bool segmentAabb(Vec2 a, Vec2 b, Vec2 bmin, Vec2 bmax, float* tHit) {
  Vec2 d = b - a;
  float tmin = 0.0f, tmax = 1.0f;
  const std::array<float, 2> av{a.x, a.y}, dv{d.x, d.y}, lo{bmin.x, bmin.y}, hi{bmax.x, bmax.y};
  for (std::size_t i = 0; i < 2; ++i) {
    if (std::abs(dv[i]) < 1e-9f) {
      if (av[i] < lo[i] || av[i] > hi[i]) return false;
    } else {
      float t1 = (lo[i] - av[i]) / dv[i];
      float t2 = (hi[i] - av[i]) / dv[i];
      if (t1 > t2) std::swap(t1, t2);
      tmin = std::max(tmin, t1);
      tmax = std::min(tmax, t2);
      if (tmin > tmax) return false;
    }
  }
  if (tHit) *tHit = tmin;
  return true;
}

namespace {
float resolveVelocity(Vehicle& v, Vec2 n) {
  float vn = dot(v.vel(), n);
  if (vn >= 0.0f) return 0.0f;
  Vec2 vel = v.vel() - n * (1.25f * vn); // restitution 0.25
  float vn2 = dot(vel, n);
  Vec2 vt = vel - n * vn2;
  v.setVel(n * vn2 + vt * 0.86f); // tangential scrub
  v.setYawRate(v.yawRate() * 0.55f);
  return v.params().mass * std::abs(1.25f * vn);
}
} // namespace

float Garage::collide(Vehicle& v) const {
  float maxJ = 0.0f;
  const float rBound = std::hypot(v.params().halfLength, v.params().halfWidth);
  Vec2 p0{v.prevPose().x, v.prevPose().y};

  for (const Pillar& p : pillars) {
    // Anti-tunneling: sweep the center segment against the pillar expanded by
    // the car's bounding radius; rewind to time-of-impact before resolving.
    Vec2 bmin{p.c.x - p.half - rBound, p.c.y - p.half - rBound};
    Vec2 bmax{p.c.x + p.half + rBound, p.c.y + p.half + rBound};
    float t = 0.0f;
    if (segmentAabb(p0, v.pos(), bmin, bmax, &t) && t < 1.0f) {
      v.setPos(lerp(p0, v.pos(), std::max(t - 0.02f, 0.0f)));
    }
    Vec2 n; float d = 0.0f;
    if (satOverlap(carObb(v), p, &n, &d)) {
      v.setPos(v.pos() + n * d);
      maxJ = std::max(maxJ, resolveVelocity(v, n));
    }
  }

  // Perimeter walls as inward half-planes: positional test cannot tunnel.
  Vec2 f{std::cos(v.yaw()), std::sin(v.yaw())};
  Vec2 l{-f.y, f.x};
  const std::array<Vec2, 4> normals{Vec2{-1, 0}, Vec2{1, 0}, Vec2{0, -1}, Vec2{0, 1}};
  const std::array<float, 4> bounds{hx, hx, hz, hz};
  for (std::size_t i = 0; i < 4; ++i) {
    Vec2 n = normals[i];
    float r = v.params().halfLength * std::abs(dot(f, n)) +
              v.params().halfWidth * std::abs(dot(l, n));
    float pen = -bounds[i] - (dot(v.pos(), n) - r);
    if (pen > 0.0f) {
      v.setPos(v.pos() + n * pen);
      maxJ = std::max(maxJ, resolveVelocity(v, n));
    }
  }
  return maxJ;
}

} // namespace sim
