#include "check.hpp"
#include "sim/vehicle.hpp"
#include <array>
#include <cstddef>

using namespace sim;

static float sumLoads(const std::array<float, 4>& w) {
  return w[0] + w[1] + w[2] + w[3];
}

int main() {
  Vehicle v;
  v.reset({0, 0}, 0);
  const float mg = v.params().mass * kGravity;
  const auto staticW = v.wheelLoads();
  const float sf = staticW[0] + staticW[1];
  const float sr = staticW[2] + staticW[3];

  // Static: conservation + front bias.
  CHECK_NEAR(sumLoads(staticW), mg, 0.05);
  CHECK(sf > sr);
  CHECK_NEAR(sf, mg * v.params().frontShare, 1.0);

  // Braking: load moves forward, total conserved, no negative/NaN loads.
  v.reset({0, 0}, 0);
  v.setVel({12, 0});
  Input brake; brake.brake = 1.0f;
  for (int i = 0; i < 240; ++i) {
    v.step(brake);
    auto w = v.wheelLoads();
    CHECK_NEAR(sumLoads(w), mg, 0.05);
    for (std::size_t k = 0; k < 4; ++k) {
      CHECK(std::isfinite(w[k]));
      CHECK(w[k] >= 0.0f);
    }
  }
  auto wb = v.wheelLoads();
  CHECK(wb[0] + wb[1] > sf + 200.0f);
  CHECK(wb[2] + wb[3] < sr - 200.0f);

  // Acceleration: load moves rearward.
  v.reset({0, 0}, 0);
  Input accel; accel.throttle = 1.0f;
  for (int i = 0; i < 240; ++i) v.step(accel);
  auto wa = v.wheelLoads();
  CHECK(wa[2] + wa[3] > sr + 150.0f);
  CHECK_NEAR(sumLoads(wa), mg, 0.05);

  // Cornering left: load moves to the right side.
  v.reset({0, 0}, 0);
  v.setVel({10, 0});
  Input corner; corner.steer = 0.5f; corner.throttle = 0.2f;
  for (int i = 0; i < 360; ++i) v.step(corner);
  auto wc = v.wheelLoads();
  CHECK(wc[1] + wc[3] > wc[0] + wc[2] + 200.0f);
  CHECK_NEAR(sumLoads(wc), mg, 0.05);

  // Extreme / hostile inputs to the load model: clamped, finite, conserved.
  for (float a : {1e6f, -1e6f}) {
    for (float b : {1e6f, -1e6f}) {
      auto w = v.computeWheelLoads(a, b);
      CHECK_NEAR(sumLoads(w), mg, 0.05);
      for (std::size_t k = 0; k < 4; ++k) {
        CHECK(std::isfinite(w[k]));
        CHECK(w[k] >= 0.0f);
      }
    }
  }
  auto nanW = v.computeWheelLoads(std::nanf(""), std::nanf(""));
  CHECK_NEAR(sumLoads(nanW), mg, 0.05);
  for (std::size_t k = 0; k < 4; ++k) CHECK(std::isfinite(nanW[k]));

  // Chaos run: alternate full inputs at speed; state stays finite & bounded.
  v.reset({0, 0}, 0);
  v.setVel({30, 0});
  for (int i = 0; i < 1200; ++i) {
    Input u;
    u.steer = (i / 60) % 2 == 0 ? 1.0f : -1.0f;
    u.throttle = 1.0f;
    u.handbrake = (i / 90) % 3 == 0;
    v.step(u);
    CHECK(v.finite());
    auto w = v.wheelLoads();
    CHECK_NEAR(sumLoads(w), mg, 0.05);
    for (std::size_t k = 0; k < 4; ++k) CHECK(w[k] >= 0.0f);
  }
  return finish("weight_transfer");
}
