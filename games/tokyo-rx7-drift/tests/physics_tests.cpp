#include "physics/collision.hpp"
#include "physics/garage_map.hpp"
#include "physics/vehicle.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, const char* file, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, expr);
    ++gFailures;
  }
}

#define CHECK(expr) check((expr), #expr, __FILE__, __LINE__)

bool approxEq(double a, double b, double eps = 1e-6) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= eps;
}

// ============================================================================
// Suite 1: Weight Transfer
// ============================================================================
void runWeightTransferTests() {
  using namespace rx7::phys;
  const VehicleParams p{};
  const GarageMap map = createTokyoGarageMap();
  const double totalWeight = p.mass * p.gravity;

  // 1a. Static equilibrium: 50:50 front/rear, 50:50 left/right, exact conservation
  const WheelLoads rest = computeWheelLoads(p, 0.0, 0.0);
  CHECK(approxEq(rest.total(), totalWeight, 1e-6));
  CHECK(approxEq(rest.frontAxle(), rest.rearAxle(), 1e-6));
  CHECK(approxEq(rest.leftSide(), rest.rightSide(), 1e-6));

  // 1b. Braking (a_long < 0): longitudinal load shifts forward
  const WheelLoads braking = computeWheelLoads(p, -8.5, 0.0);
  CHECK(approxEq(braking.total(), totalWeight, 1e-6));
  CHECK(braking.frontAxle() > rest.frontAxle() + 1000.0);
  CHECK(braking.rearAxle() < rest.rearAxle() - 1000.0);
  CHECK(approxEq(braking.leftSide(), braking.rightSide(), 1e-6));

  // 1c. Hard acceleration (a_long > 0): longitudinal load shifts rearward
  const WheelLoads accel = computeWheelLoads(p, +6.5, 0.0);
  CHECK(approxEq(accel.total(), totalWeight, 1e-6));
  CHECK(accel.rearAxle() > rest.rearAxle() + 800.0);
  CHECK(accel.frontAxle() < rest.frontAxle() - 800.0);

  // 1d. Cornering lateral transfer (left turn a_lat < 0 -> right wheels gain; right turn a_lat > 0 -> left wheels gain)
  const WheelLoads leftTurn = computeWheelLoads(p, 0.0, -9.0);
  CHECK(approxEq(leftTurn.total(), totalWeight, 1e-6));
  CHECK(leftTurn.rightSide() > leftTurn.leftSide() + 2000.0);

  const WheelLoads rightTurn = computeWheelLoads(p, 0.0, +9.0);
  CHECK(approxEq(rightTurn.total(), totalWeight, 1e-6));
  CHECK(rightTurn.leftSide() > rightTurn.rightSide() + 2000.0);

  // 1e. Extreme combined accelerations & NaN/Inf clamping: never negative, never NaN, exact conservation
  const WheelLoads extreme = computeWheelLoads(p, -60.0, 60.0);
  CHECK(approxEq(extreme.total(), totalWeight, 1e-5));
  for (double load : extreme.n) {
    CHECK(std::isfinite(load) && load >= 0.0);
  }

  const WheelLoads nanCase = computeWheelLoads(p, std::numeric_limits<double>::quiet_NaN(),
                                               std::numeric_limits<double>::infinity());
  CHECK(approxEq(nanCase.total(), totalWeight, 1e-6));
  for (double load : nanCase.n) {
    CHECK(std::isfinite(load) && load >= 0.0);
  }

  // 1f. Integrated dynamic check: acceleration shifts weight rearward, braking shifts forward
  VehicleState s{};
  resetVehicle(s, p, map);
  ControlInput fullThrottle{};
  fullThrottle.throttle = 1.0;
  for (int i = 0; i < 120; ++i) {  // 0.5 s at 240 Hz
    stepVehicle(s, fullThrottle, p, map, 1.0 / 240.0);
  }
  CHECK(approxEq(s.wheelLoads.total(), totalWeight, 1e-5));
  CHECK(s.wheelLoads.rearAxle() > s.wheelLoads.frontAxle());

  ControlInput hardBrake{};
  hardBrake.brake = 1.0;
  for (int i = 0; i < 96; ++i) {  // 0.4 s braking
    stepVehicle(s, hardBrake, p, map, 1.0 / 240.0);
  }
  CHECK(approxEq(s.wheelLoads.total(), totalWeight, 1e-5));
  CHECK(s.wheelLoads.frontAxle() > s.wheelLoads.rearAxle());
}

// ============================================================================
// Suite 2: Tire Slip & Drift Behavior
// ============================================================================
void runTireSlipTests() {
  using namespace rx7::phys;
  const VehicleParams p{};
  const GarageMap map = createTokyoGarageMap();

  // 2a. Zero-velocity and near-zero velocity stability (no division-by-zero spikes or NaNs)
  for (double v : {0.0, 1e-9, 1e-5, -1e-5}) {
    const TireForces tf = computeTireForces(v, v, 0.0, 3100.0, 0.0, 0.0, true, false);
    CHECK(std::isfinite(tf.fx) && std::isfinite(tf.fy));
    CHECK(std::isfinite(tf.slipAngle) && std::isfinite(tf.slipRatio));
    CHECK(std::abs(tf.fx) < 1.0 && std::abs(tf.fy) < 1.0);
  }

  // Idle parked vehicle remains rock-solid at rest over 1 second
  VehicleState parked{};
  resetVehicle(parked, p, map);
  ControlInput neutral{};
  for (int i = 0; i < 240; ++i) {
    stepVehicle(parked, neutral, p, map, 1.0 / 240.0);
  }
  CHECK(length(parked.vel) < 1e-4);
  CHECK(std::abs(parked.yawRate) < 1e-4);

  // 2b. Peak-grip saturation curve: lateral force rises to a peak then saturates/falls off smoothly
  const TireForces smallSlip = computeTireForces(18.0, 1.2, 18.0, 3100.0, 0.0, 0.0, true, false);
  const TireForces peakSlip = computeTireForces(18.0, 3.6, 18.0, 3100.0, 0.0, 0.0, true, false);
  const TireForces deepSlip = computeTireForces(18.0, 14.0, 18.0, 3100.0, 0.0, 0.0, true, false);
  CHECK(smallSlip.fy < 0.0 && peakSlip.fy < 0.0 && deepSlip.fy < 0.0);  // Restoring force opposes +vLat
  CHECK(std::abs(peakSlip.fy) > std::abs(smallSlip.fy));
  CHECK(std::abs(deepSlip.fy) < std::abs(peakSlip.fy));  // Progressive post-peak saturation

  // 2c. Controllable oversteer slide initiation & counter-steer recovery
  // Start in open central plaza heading -Z at 18 m/s
  VehicleState driftCar{};
  resetVehicle(driftCar, p, map);
  driftCar.pos = {0.0, 10.0};
  driftCar.vel = {0.0, -18.0};
  driftCar.rearWheelSpeed = 18.0;

  // Initiate left oversteer drift: steer left + handbrake kick + throttle
  ControlInput initiate{};
  initiate.steer = 1.0;
  initiate.throttle = 1.0;
  initiate.handbrake = true;
  for (int i = 0; i < 72; ++i) {  // 0.30 s kick
    stepVehicle(driftCar, initiate, p, map, 1.0 / 240.0);
  }
  initiate.handbrake = false;
  for (int i = 0; i < 72; ++i) {  // 0.30 s power slide
    stepVehicle(driftCar, initiate, p, map, 1.0 / 240.0);
  }

  const double driftYawRate = driftCar.yawRate;
  const double driftSlipAbs = std::abs(driftCar.bodySlipDeg);
  CHECK(driftYawRate > 0.45);       // Rotating left into the slide
  CHECK(driftSlipAbs > 10.0);       // Real oversteer slip angle achieved
  CHECK(std::isfinite(driftCar.pos.x) && std::isfinite(driftCar.pos.z));

  // Counter-steer recovery: steer right (-1.0) with light throttle -> yaw rate must drop/reverse cleanly
  ControlInput counter{};
  counter.steer = -1.0;
  counter.throttle = 0.25;
  for (int i = 0; i < 120; ++i) {  // 0.50 s counter-steer
    stepVehicle(driftCar, counter, p, map, 1.0 / 240.0);
  }
  CHECK(driftCar.yawRate < driftYawRate - 0.5);  // Counter-steer actively arrests/reverses oversteer yaw
  CHECK(std::isfinite(driftCar.yawRate) && std::isfinite(driftCar.bodySlipDeg));
}

// ============================================================================
// Suite 3: Pillar & Wall Collision Math
// ============================================================================
void runCollisionTests() {
  using namespace rx7::phys;
  const VehicleParams p{};
  const GarageMap map = createTokyoGarageMap();

  // 3a. Oriented car vs pillar SAT detection & exact MTV separation
  const PillarBox& pillar = map.pillars.front();
  CarOBB overlapping{};
  overlapping.center = {pillar.center.x + pillar.halfWidth + 0.55, pillar.center.z + 0.25};
  overlapping.yaw = 0.52;  // ~30 deg rotated
  overlapping.halfWidth = p.halfWidth;
  overlapping.halfLength = p.halfLength;

  const CollisionContact c = detectCarPillarCollision(overlapping, pillar);
  CHECK(c.hit);
  CHECK(c.penetration > 0.0);
  CHECK(approxEq(length(c.normal), 1.0, 1e-6));

  CarOBB separated = overlapping;
  separated.center += c.mtv + c.normal * 1e-4;
  CHECK(!detectCarPillarCollision(separated, pillar).hit);

  // 3b. Rotated car vs corner perimeter walls MTV
  CarOBB wallHit{};
  wallHit.center = {map.halfWidth - 0.3, map.halfLength - 0.3};
  wallHit.yaw = 0.785;  // 45 deg
  wallHit.halfWidth = p.halfWidth;
  wallHit.halfLength = p.halfLength;

  const CollisionContact wc = detectCarWallCollision(wallHit, map);
  CHECK(wc.hit);
  CarOBB wallFixed = wallHit;
  wallFixed.center += wc.mtv + wc.normal * 1e-4;
  CHECK(!detectCarWallCollision(wallFixed, map).hit);

  // 3c. High-speed anti-tunneling against a concrete pillar (95 m/s directly into pillar)
  Vec2 pos{pillar.center.x, pillar.center.z + 4.0};
  Vec2 vel{0.0, -95.0};  // 95 m/s * 0.1 s = 9.5 m displacement across a 1.7 m pillar
  double yaw = 0.0;
  double yawRate = 0.0;
  const CollisionResolution pRes = moveAndCollideCar(
      pos, vel, yaw, yawRate, p.halfWidth, p.halfLength, p.mass, p.yawInertia, 0.10, map);

  CHECK(pRes.collided);
  CHECK(pRes.maxImpactSpeed > 50.0);
  CHECK(pos.z > pillar.center.z);  // Did NOT tunnel through to the -Z side of the pillar
  CHECK(vel.z > 0.0);              // Deflected back toward +Z
  CHECK(!detectCarPillarCollision(CarOBB{pos, yaw, p.halfWidth, p.halfLength}, pillar).hit);

  // 3d. High-speed anti-tunneling against perimeter wall (120 m/s toward east wall)
  Vec2 wPos{map.halfWidth - 3.5, 0.0};
  Vec2 wVel{120.0, 0.0};
  double wYaw = -kPi * 0.5;
  double wYawRate = 0.0;
  const CollisionResolution wRes = moveAndCollideCar(
      wPos, wVel, wYaw, wYawRate, p.halfWidth, p.halfLength, p.mass, p.yawInertia, 0.10, map);

  CHECK(wRes.collided);
  CHECK(wRes.maxImpactSpeed > 80.0);
  CHECK(wPos.x < map.halfWidth);   // Strictly inside east wall
  CHECK(wVel.x < 0.0);             // Deflected back inside arena
  CHECK(!detectCarWallCollision(CarOBB{wPos, wYaw, p.halfWidth, p.halfLength}, map).hit);

  // 3e. Clean reset invariants
  VehicleState dirty{};
  resetVehicle(dirty, p, map);
  dirty.pos = {pillar.center.x, pillar.center.z};
  dirty.vel = {30.0, -25.0};
  dirty.yawRate = 4.2;
  dirty.driftScoreCurrent = 5000.0;
  dirty.driftScoreTotal = 12000.0;

  VehicleState fresh{};
  resetVehicle(fresh, p, map);
  resetVehicle(dirty, p, map);

  CHECK(!isCarCollidingAny(CarOBB{dirty.pos, dirty.yaw, p.halfWidth, p.halfLength}, map));
  CHECK(approxEq(dirty.pos.x, fresh.pos.x) && approxEq(dirty.pos.z, fresh.pos.z));
  CHECK(approxEq(length(dirty.vel), 0.0));
  CHECK(approxEq(dirty.yawRate, 0.0));
  CHECK(approxEq(dirty.driftScoreCurrent, 0.0) && approxEq(dirty.driftScoreTotal, 0.0));
  CHECK(approxEq(dirty.wheelLoads.total(), p.mass * p.gravity, 1e-6));
}

}  // namespace

int main(int argc, char** argv) {
  std::string_view suite = "all";
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string_view(argv[i]) == "--suite") {
      suite = argv[i + 1];
    }
  }

  if (suite == "all" || suite == "weight_transfer") {
    runWeightTransferTests();
  }
  if (suite == "all" || suite == "tire_slip") {
    runTireSlipTests();
  }
  if (suite == "all" || suite == "collision") {
    runCollisionTests();
  }

  if (gFailures == 0) {
    std::printf("[PASS] rx7_physics_tests (%.*s)\n", static_cast<int>(suite.size()), suite.data());
    return 0;
  }
  std::fprintf(stderr, "[FAILED] %d assertion(s) failed\n", gFailures);
  return 1;
}
