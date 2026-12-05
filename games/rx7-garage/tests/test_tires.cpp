#include "check.hpp"
#include "sim/vehicle.hpp"
#include <cmath>

using namespace sim;

int main() {
  const float fz = 3100.0f, mu = 1.05f, cap = mu * fz;

  // Slip angle: zero-safe, bounded, odd.
  CHECK_NEAR(Vehicle::slipAngleOf(0, 0), 0.0f, 1e-6);
  CHECK(std::isfinite(Vehicle::slipAngleOf(1e-8f, 1e-8f)));
  CHECK(std::abs(Vehicle::slipAngleOf(0.0f, 50.0f)) < 1.6f);
  CHECK_NEAR(Vehicle::slipAngleOf(10, 2), -Vehicle::slipAngleOf(10, -2), 1e-6);

  // Lateral curve: bounded by friction circle, monotone near zero,
  // peak near ~0.15 rad, post-peak falloff (slide grip < peak grip).
  for (float a = -3.0f; a <= 3.0f; a += 0.05f) {
    float f = Vehicle::tireLateral(a, fz, mu);
    CHECK(std::isfinite(f));
    CHECK(std::abs(f) <= cap * 1.05f);
  }
  float f02 = Vehicle::tireLateral(0.02f, fz, mu);
  float f05 = Vehicle::tireLateral(0.05f, fz, mu);
  float f15 = Vehicle::tireLateral(0.15f, fz, mu);
  float f80 = Vehicle::tireLateral(0.80f, fz, mu);
  CHECK(f02 > 0.0f && f05 > f02 && f15 > f05);
  CHECK(f15 > 0.85f * cap);
  CHECK(f80 < f15); // saturation with falloff -> controllable slides
  CHECK_NEAR(Vehicle::tireLateral(0.0f, fz, mu), 0.0f, 1e-6);

  // Zero velocity / zero input: perfectly still, no division spikes.
  Vehicle v;
  v.reset({0, 0}, 0);
  Input idle;
  for (int i = 0; i < 480; ++i) v.step(idle);
  CHECK_NEAR(v.pos().x, 0.0f, 1e-6);
  CHECK_NEAR(v.pos().y, 0.0f, 1e-6);
  CHECK_NEAR(v.speed(), 0.0f, 1e-6);
  CHECK(v.finite());

  // Gentle creep stays straight and finite.
  v.reset({0, 0}, 0);
  Input creep; creep.throttle = 0.15f;
  for (int i = 0; i < 720; ++i) v.step(creep);
  CHECK(v.speed() < 6.0f);
  CHECK(std::abs(v.yaw()) < 0.05f);
  CHECK(v.finite());

  // Drift initiation: handbrake + steer + power at 14 m/s -> real slide.
  v.reset({0, 0}, 0);
  v.setVel({14, 0});
  Input drift; drift.steer = 0.6f; drift.throttle = 0.8f; drift.handbrake = true;
  for (int i = 0; i < 192; ++i) v.step(drift); // 0.8 s
  float beta0 = v.slipAngle();
  CHECK(std::abs(beta0) > 0.15f);
  CHECK(std::abs(v.yawRate()) > 0.3f);
  CHECK(std::abs(v.yawRate()) <= 6.5f);
  CHECK(v.rearSlipMetric() > 0.2f);
  CHECK(v.finite());

  // Counter-steer recovery: opposite steer, moderate power, no handbrake.
  Input recover;
  recover.steer = v.yawRate() > 0.0f ? -1.0f : 1.0f;
  recover.throttle = 0.35f;
  for (int i = 0; i < 600; ++i) v.step(recover); // 2.5 s
  CHECK(v.finite());
  CHECK(std::abs(v.slipAngle()) < 0.6f * std::abs(beta0));

  // Neutral settle afterwards.
  Input neutral;
  for (int i = 0; i < 720; ++i) v.step(neutral); // 3 s
  CHECK(v.finite());
  CHECK(std::abs(v.slipAngle()) < 0.25f);
  CHECK(std::abs(v.yawRate()) < 0.8f);

  // Determinism: identical input scripts produce bit-identical states.
  auto script = [](Vehicle& c) {
    c.reset({-5, 3}, 0.4f);
    c.setVel({12, 1});
    for (int i = 0; i < 600; ++i) {
      Input u;
      u.steer = i < 150 ? 0.7f : (i < 300 ? -0.5f : 0.1f);
      u.throttle = i < 400 ? 0.9f : 0.2f;
      u.handbrake = i > 100 && i < 180;
      c.step(u);
    }
  };
  Vehicle a, b;
  script(a);
  script(b);
  CHECK(a.pos().x == b.pos().x && a.pos().y == b.pos().y);
  CHECK(a.yaw() == b.yaw() && a.yawRate() == b.yawRate());
  CHECK(a.vel().x == b.vel().x && a.vel().y == b.vel().y);
  CHECK(a.rpm() == b.rpm());
  return finish("tires");
}
