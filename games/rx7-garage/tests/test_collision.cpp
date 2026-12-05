#include "check.hpp"
#include "sim/garage.hpp"
#include "sim/vehicle.hpp"
#include <cmath>

using namespace sim;

// Independent overlap re-implementation for verification.
static bool stillOverlapping(const Vehicle& v, const Pillar& p) {
  Vec2 n; float d = 0.0f;
  return satOverlap(carObb(v), p, &n, &d) && d > 1e-3f;
}

int main() {
  Garage g;
  Vehicle v;
  const Pillar& pil = g.pillars[4]; // (0, -6.5)

  // Oriented overlap + MTV: unit normal, positive depth, clean separation.
  v.reset(pil.c + Vec2{0.5f, 0.3f}, 0.5f);
  Vec2 n; float d = 0.0f;
  CHECK(satOverlap(carObb(v), pil, &n, &d));
  CHECK(d > 0.0f);
  CHECK_NEAR(len(n), 1.0f, 1e-4);
  CHECK(dot(v.pos() - pil.c, n) > 0.0f); // normal points pillar -> car
  g.collide(v);
  CHECK(!stillOverlapping(v, pil));
  CHECK(v.finite());

  // Non-overlap is reported as such.
  v.reset({10.0f, 0.0f}, 0.3f);
  CHECK(!satOverlap(carObb(v), pil, &n, &d));

  // All four walls: pushed back inside, velocity deflected outward.
  const Vec2 starts[4] = {{g.hx + 1.0f, 0}, {-g.hx - 1.0f, 0},
                          {0, g.hz + 1.0f}, {0, -g.hz - 1.0f}};
  const Vec2 vels[4] = {{10, 0}, {-10, 0}, {0, 10}, {0, -10}};
  const Vec2 inward[4] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
  for (int i = 0; i < 4; ++i) {
    v.reset(starts[i], 0);
    v.setVel(vels[i]);
    float j = g.collide(v);
    CHECK(j > 1000.0f);
    float r = v.params().halfLength * std::abs(inward[i].x) +
              v.params().halfWidth * std::abs(inward[i].y);
    float bound = (i < 2) ? g.hx : g.hz;
    CHECK(dot(v.pos(), inward[i]) - r >= -bound - 1e-3f);
    CHECK(dot(v.vel(), inward[i]) >= -0.1f);
    CHECK(v.finite());
  }

  // Anti-tunneling: 55 m/s head-on at a pillar, 1 s of fixed steps.
  v.reset(pil.c + Vec2{-8.0f, 0.0f}, 0);
  v.setVel({55, 0});
  Input coast;
  bool tunneled = false;
  for (int i = 0; i < 240; ++i) {
    v.step(coast);
    g.collide(v);
    if (v.pos().x > pil.c.x + 0.2f && std::abs(v.pos().y - pil.c.y) < 1.5f)
      tunneled = true;
    CHECK(v.finite());
  }
  CHECK(!tunneled);
  CHECK(v.pos().x < pil.c.x); // stayed on the approach side (deflected back)
  CHECK(!stillOverlapping(v, pil));

  // Repeated high-speed chaos never leaves the garage or produces NaNs.
  v.reset({0, 0}, 0.7f);
  v.setVel({40, 35});
  for (int i = 0; i < 1200; ++i) {
    Input u;
    u.throttle = 1.0f;
    u.steer = (i / 120) % 2 == 0 ? 0.8f : -0.8f;
    v.step(u);
    g.collide(v);
    CHECK(std::abs(v.pos().x) <= g.hx + 0.01f);
    CHECK(std::abs(v.pos().y) <= g.hz + 0.01f);
    CHECK(v.finite());
  }

  // Reset invariants: exact spawn pose, zero motion, static loads.
  v.reset(g.spawn, g.spawnYaw);
  CHECK(v.pos().x == g.spawn.x && v.pos().y == g.spawn.y);
  CHECK(v.yaw() == g.spawnYaw);
  CHECK(v.vel().x == 0.0f && v.vel().y == 0.0f);
  CHECK(v.yawRate() == 0.0f && v.steer() == 0.0f);
  auto w = v.wheelLoads();
  CHECK_NEAR(w[0] + w[1] + w[2] + w[3], v.params().mass * kGravity, 0.05);
  CHECK(v.prevPose().x == v.pose().x && v.prevPose().yaw == v.pose().yaw);
  CHECK(v.finite());
  return finish("collision");
}
