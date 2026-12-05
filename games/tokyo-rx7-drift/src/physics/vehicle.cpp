#include "physics/vehicle.hpp"

#include <algorithm>
#include <cmath>

namespace rx7::phys {

namespace {

double sanitizeFinite(double v, double fallback = 0.0) noexcept {
  return std::isfinite(v) ? v : fallback;
}

// Conservative projection onto the non-negative simplex:
// every load >= 0 and sum(loads) == targetTotal.
void projectLoadsConservative(std::array<double, 4>& loads, double targetTotal) noexcept {
  for (int iter = 0; iter < 4; ++iter) {
    double deficit = 0.0;
    int positiveCount = 0;
    for (double& f : loads) {
      if (!std::isfinite(f) || f < 0.0) {
        if (std::isfinite(f)) {
          deficit += -f;
        }
        f = 0.0;
      } else if (f > 0.0) {
        ++positiveCount;
      }
    }
    if (deficit <= 1e-12 || positiveCount == 0) {
      break;
    }
    const double share = deficit / static_cast<double>(positiveCount);
    for (double& f : loads) {
      if (f > 0.0) {
        f -= share;
      }
    }
  }

  double sum = loads[0] + loads[1] + loads[2] + loads[3];
  if (!std::isfinite(sum) || sum <= 1e-9) {
    const double eq = targetTotal * 0.25;
    loads = {eq, eq, eq, eq};
    return;
  }

  const double scale = targetTotal / sum;
  for (double& f : loads) {
    f = std::max(0.0, f * scale);
  }
}

double pacejkaLateralNormalized(double slipAngle, double B, double C, double E) noexcept {
  const double bx = B * slipAngle;
  return std::sin(C * std::atan(bx - E * (bx - std::atan(bx))));
}

}  // namespace

WheelLoads computeWheelLoads(const VehicleParams& p, double accelLong, double accelLat) noexcept {
  WheelLoads out{};
  const double totalWeight = std::max(1.0, p.mass * p.gravity);

  // If inputs are non-finite, return exact static distribution
  if (!std::isfinite(accelLong) || !std::isfinite(accelLat)) {
    const double frontStatic = totalWeight * (p.cgToRear / p.wheelbase);
    const double rearStatic = totalWeight * (p.cgToFront / p.wheelbase);
    out.n = {frontStatic * 0.5, frontStatic * 0.5, rearStatic * 0.5, rearStatic * 0.5};
    return out;
  }

  // Static axle weights
  const double staticFront = totalWeight * (p.cgToRear / p.wheelbase);
  const double staticRear = totalWeight * (p.cgToFront / p.wheelbase);

  // Longitudinal weight transfer:
  // accelLong > 0 (accelerating forward) shifts load rearward;
  // accelLong < 0 (braking) shifts load forward.
  const double dLong = p.mass * accelLong * (p.cgHeight / p.wheelbase);
  const double frontAxle = staticFront - dLong;
  const double rearAxle = staticRear + dLong;

  // Lateral weight transfer:
  // accelLat > 0 (turning right, centripetal toward +right) shifts load to OUTSIDE (left) wheels.
  // accelLat < 0 (turning left, centripetal toward -right) shifts load to OUTSIDE (right) wheels.
  const double dLatTotal = p.mass * accelLat * (p.cgHeight / p.trackWidth);
  const double dLatFront = dLatTotal * p.frontRollShare;
  const double dLatRear = dLatTotal * p.rearRollShare;

  out.n[static_cast<std::size_t>(WheelId::FL)] = frontAxle * 0.5 + dLatFront;
  out.n[static_cast<std::size_t>(WheelId::FR)] = frontAxle * 0.5 - dLatFront;
  out.n[static_cast<std::size_t>(WheelId::RL)] = rearAxle * 0.5 + dLatRear;
  out.n[static_cast<std::size_t>(WheelId::RR)] = rearAxle * 0.5 - dLatRear;

  projectLoadsConservative(out.n, totalWeight);
  return out;
}

TireForces computeTireForces(double vLong,
                             double vLat,
                             double wheelSurfaceSpeed,
                             double normalLoad,
                             double driveForceRequest,
                             double brakeForceRequest,
                             bool isRear,
                             bool handbrake) noexcept {
  TireForces out{};
  vLong = sanitizeFinite(vLong);
  vLat = sanitizeFinite(vLat);
  wheelSurfaceSpeed = sanitizeFinite(wheelSurfaceSpeed);
  normalLoad = std::max(0.0, sanitizeFinite(normalLoad));
  driveForceRequest = sanitizeFinite(driveForceRequest);
  brakeForceRequest = std::max(0.0, sanitizeFinite(brakeForceRequest));

  if (normalLoad <= 1e-6) {
    return out;
  }

  // Smooth low-speed regularization prevents atan2/division spikes near v = 0
  constexpr double kVelEps = 1.4;
  const double smoothLongDenom = std::sqrt(vLong * vLong + kVelEps * kVelEps);
  const double speed = std::hypot(vLong, vLat);

  // Slip angle: positive when wheel slides toward +right; restoring Fy opposes vLat.
  out.slipAngle = std::atan2(vLat, smoothLongDenom);

  // Longitudinal slip ratio (smooth at zero velocity)
  const double slipDenom = std::max(smoothLongDenom, std::abs(wheelSurfaceSpeed) + kVelEps);
  out.slipRatio = std::clamp((wheelSurfaceSpeed - vLong) / slipDenom, -1.5, 1.5);

  // FD3S drift tire compound: crisp front bite, progressive rear breakaway past peak slip
  const double muPeak = isRear ? (handbrake ? 0.56 : 1.00) : 1.14;
  const double B = isRear ? 7.6 : 8.8;
  const double C = isRear ? 1.58 : 1.42;
  const double E = isRear ? 0.52 : 0.30;

  const double maxForce = muPeak * normalLoad;

  // Longitudinal force from throttle + braking (with smooth zero-speed braking ramp)
  double fxCmd = driveForceRequest;
  if (brakeForceRequest > 0.0) {
    const double brakeSign = std::tanh(vLong * 2.5);
    fxCmd -= brakeForceRequest * brakeSign;
  }
  if (isRear && handbrake) {
    fxCmd -= 0.72 * normalLoad * std::tanh(vLong * 2.5);
  }
  const double fxClamped = std::clamp(fxCmd, -maxForce, maxForce);

  // Friction-circle coupling: high longitudinal drive/brake reduces available lateral grip
  const double fxFrac = std::min(0.96, std::abs(fxClamped) / std::max(1.0, maxForce));
  const double latCapacityScale = std::sqrt(std::max(0.10, 1.0 - fxFrac * fxFrac));

  // Pacejka lateral curve; low-speed damping blend prevents parked jitter
  const double lowSpeedBlend = std::clamp(speed / 1.2, 0.0, 1.0);
  const double pacejkaFy =
      -pacejkaLateralNormalized(out.slipAngle, B, C, E) * maxForce * latCapacityScale;
  const double viscousFy = -vLat * (2.4 * normalLoad / kVelEps);
  const double fyRaw = lerp(viscousFy, pacejkaFy, lowSpeedBlend);

  out.fx = fxClamped;
  out.fy = std::clamp(fyRaw, -maxForce * latCapacityScale, maxForce * latCapacityScale);

  // Slip intensity [0, 1] for tire screech synthesis and skid marks
  const double absAlpha = std::abs(out.slipAngle);
  const double latSlipNorm = std::clamp((absAlpha - 0.14) / 0.42, 0.0, 1.0);
  const double longSlipNorm = std::clamp((std::abs(out.slipRatio) - 0.18) / 0.55, 0.0, 1.0);
  const double speedGate = std::clamp((speed - 2.0) / 5.0, 0.0, 1.0);
  out.slipIntensity = std::clamp(std::max(latSlipNorm, longSlipNorm) * speedGate, 0.0, 1.0);

  return out;
}

void resetVehicle(VehicleState& state, const VehicleParams& params, const GarageMap& map) noexcept {
  state = VehicleState{};
  state.pos = map.spawnPos;
  state.yaw = map.spawnYaw;
  state.wheelLoads = computeWheelLoads(params, 0.0, 0.0);
  state.engineRpm = 1000.0;
  state.gear = 1;
}

void stepVehicle(VehicleState& state,
                 const ControlInput& input,
                 const VehicleParams& params,
                 const GarageMap& map,
                 double dt) noexcept {
  if (dt <= 0.0 || !std::isfinite(dt)) {
    return;
  }

  const double throttle = std::clamp(sanitizeFinite(input.throttle), 0.0, 1.0);
  const double brake = std::clamp(sanitizeFinite(input.brake), 0.0, 1.0);
  const double steerCmd = std::clamp(sanitizeFinite(input.steer), -1.0, 1.0);

  // Speed-sensitive steering limit: full lock available for deep drifts, slightly tamed at high speed
  const double speed = length(state.vel);
  const double speedFactor = 1.0 / (1.0 + 0.008 * speed * speed * 0.15);
  const double targetSteer = steerCmd * params.maxSteerAngle * std::clamp(speedFactor, 0.68, 1.0);
  const double maxSteerDelta = params.steerRate * dt;
  state.steerAngle += std::clamp(targetSteer - state.steerAngle, -maxSteerDelta, maxSteerDelta);

  // Compute current weight transfer from filtered local accelerations
  state.wheelLoads = computeWheelLoads(params, state.accelLong, state.accelLat);

  const Vec2 fwd = forwardFromYaw(state.yaw);
  const Vec2 right = rightFromYaw(state.yaw);

  const double vForward = dot(state.vel, fwd);
  const double vRight = dot(state.vel, right);

  // Wheel local offsets (right, forward)
  const double halfT = params.trackWidth * 0.5;
  const std::array<std::pair<double, double>, 4> wheelOffsets{{
      {-halfT, params.cgToFront},   // FL
      {+halfT, params.cgToFront},   // FR
      {-halfT, -params.cgToRear},   // RL
      {+halfT, -params.cgToRear},   // RR
  }};

  // Rear-wheel drive torque distribution (13B-REW twin turbo pull + reverse gear)
  double totalDriveReq = 0.0;
  if (input.reverse && vForward < 1.5) {
    totalDriveReq = -params.maxDriveForce * 0.42 * throttle;
  } else {
    // Taper thrust slightly at very high speed for realistic top speed in the garage (~155 km/h)
    const double speedTaper = std::clamp(1.0 - (std::max(0.0, vForward) / 48.0), 0.15, 1.0);
    totalDriveReq = params.maxDriveForce * throttle * speedTaper;
  }

  // Update driven rear wheel surface speed (wheelspin under heavy throttle or lock on handbrake)
  if (input.handbrake) {
    state.rearWheelSpeed = lerp(state.rearWheelSpeed, 0.0, std::clamp(dt * 18.0, 0.0, 1.0));
  } else {
    const double targetWheelSpeed = vForward + (totalDriveReq / params.maxDriveForce) * 9.5;
    state.rearWheelSpeed =
        lerp(state.rearWheelSpeed, targetWheelSpeed, std::clamp(dt * 10.0, 0.0, 1.0));
  }

  // Brake bias: 65% front, 35% rear
  const double frontBrakePerWheel = params.maxBrakeForce * brake * 0.325;
  const double rearBrakePerWheel = params.maxBrakeForce * brake * 0.175;

  double totalFxLocal = 0.0;
  double totalFyLocal = 0.0;
  double totalYawTorque = 0.0;
  double maxScreech = 0.0;

  for (std::size_t i = 0; i < 4; ++i) {
    const bool isRear = (i >= 2);
    const double wx = wheelOffsets[i].first;   // +right
    const double wz = wheelOffsets[i].second;  // +forward
    const double steer = isRear ? 0.0 : state.steerAngle;

    // Velocity of wheel hub in car local frame (right, forward):
    // Positive yawRate turns left, so front axle (+wz) moves toward -right (-yawRate * wz),
    // and right side (+wx) moves toward +forward (+yawRate * wx).
    const double hubVLong = vForward + state.yawRate * wx;
    const double hubVLat = vRight - state.yawRate * wz;

    // Rotate hub velocity into steered wheel frame (steer > 0 rotates wheel nose toward -right)
    const double c = std::cos(steer);
    const double s = std::sin(steer);
    const double wheelVLong = hubVLong * c - hubVLat * s;
    const double wheelVLat = hubVLong * s + hubVLat * c;

    const double driveReq = isRear ? (totalDriveReq * 0.5) : 0.0;
    const double brakeReq = isRear ? rearBrakePerWheel : frontBrakePerWheel;
    const double wSurf = isRear ? state.rearWheelSpeed : hubVLong;

    const TireForces tf = computeTireForces(
        wheelVLong, wheelVLat, wSurf, state.wheelLoads.n[i], driveReq, brakeReq, isRear, input.handbrake);
    state.lastTires[i] = tf;
    maxScreech = std::max(maxScreech, tf.slipIntensity);

    // Rotate tire force back into car local frame (+forward, +right)
    const double fLongCar = tf.fx * c + tf.fy * s;
    const double fLatCar = -tf.fx * s + tf.fy * c;

    totalFxLocal += fLongCar;
    totalFyLocal += fLatCar;

    // Yaw torque (+CCW / left):
    // Forward force on right side (+wx) turns left (+torque).
    // Rightward force at front (+wz) turns right (-torque).
    totalYawTorque += wx * fLongCar - wz * fLatCar;

    // Update wheel visual spin angle
    const double spinVel = isRear ? state.rearWheelSpeed : wheelVLong;
    state.wheelSpin[i] = wrapAngle(state.wheelSpin[i] + (spinVel / params.wheelRadius) * dt);
  }

  // Aerodynamic drag + rolling resistance
  const double dragForce = -params.aeroDrag * vForward * std::abs(vForward);
  const double rollForce = -params.rollingResist * std::tanh(vForward * 3.0);
  totalFxLocal += dragForce + rollForce;

  // Subtle aerodynamic/chassis yaw damping for crisp slide control
  const double yawDamping = -180.0 * state.yawRate;
  totalYawTorque += yawDamping;

  const double rawAccelLong = totalFxLocal / params.mass;
  const double rawAccelLat = totalFyLocal / params.mass;
  const double yawAccel = totalYawTorque / params.yawInertia;

  // Low-pass filter accelerations to emulate spring/damper suspension load transfer lag (~12 Hz)
  const double filterAlpha = std::clamp(dt * 12.0, 0.0, 1.0);
  state.accelLong = lerp(state.accelLong, rawAccelLong, filterAlpha);
  state.accelLat = lerp(state.accelLat, rawAccelLat, filterAlpha);

  // Visual pitch & roll angles driven directly by filtered weight transfer accelerations
  state.pitchAngle = std::clamp(-state.accelLong * 0.0042, -0.055, 0.055);
  state.rollAngle = std::clamp(state.accelLat * 0.0055, -0.075, 0.075);

  // Integrate velocity & yaw rate in world coordinates
  const Vec2 worldAccel = fwd * rawAccelLong + right * rawAccelLat;
  state.vel += worldAccel * dt;
  state.yawRate += yawAccel * dt;

  // Clean low-speed standstill settle when coasting/braking nearly stopped
  if (throttle < 0.02 && length(state.vel) < 0.12 && std::abs(state.yawRate) < 0.05) {
    state.vel = state.vel * std::max(0.0, 1.0 - dt * 10.0);
    state.yawRate *= std::max(0.0, 1.0 - dt * 10.0);
  }

  // Swept anti-tunneling movement & pillar/wall collision resolution
  const CollisionResolution col = moveAndCollideCar(state.pos,
                                                    state.vel,
                                                    state.yaw,
                                                    state.yawRate,
                                                    params.halfWidth,
                                                    params.halfLength,
                                                    params.mass,
                                                    params.yawInertia,
                                                    dt,
                                                    map);
  state.lastImpactSpeed = col.maxImpactSpeed;

  // Recompute telemetry
  const Vec2 newFwd = forwardFromYaw(state.yaw);
  const Vec2 newRight = rightFromYaw(state.yaw);
  const double newVLong = dot(state.vel, newFwd);
  const double newVLat = dot(state.vel, newRight);
  const double newSpeed = length(state.vel);
  state.speedKmh = newSpeed * 3.6;
  state.braking = (brake > 0.08) || input.handbrake;

  if (newSpeed > 1.5) {
    state.bodySlipDeg = std::atan2(newVLat, std::abs(newVLong) + 0.5) * (180.0 / kPi);
  } else {
    state.bodySlipDeg = 0.0;
  }

  // Drift detection & scoring
  const double absSlipDeg = std::abs(state.bodySlipDeg);
  const bool activeDrift = (newSpeed > 4.5 && absSlipDeg > 11.0 && !col.collided);
  state.drifting = activeDrift;

  if (col.collided && col.maxImpactSpeed > 3.2) {
    // Hard wall/pillar crash cancels active combo
    state.driftScoreCurrent = 0.0;
    state.driftMultiplier = 1.0;
    state.driftHoldTimer = 0.0;
  } else if (activeDrift) {
    state.driftHoldTimer = 1.1;
    const double rate = (absSlipDeg * 2.2 + newSpeed * 3.5) * state.driftMultiplier;
    state.driftScoreCurrent += rate * dt;
    state.driftMultiplier = std::min(5.0, state.driftMultiplier + dt * 0.28);
  } else if (state.driftHoldTimer > 0.0) {
    state.driftHoldTimer -= dt;
    if (state.driftHoldTimer <= 0.0) {
      state.driftScoreTotal += state.driftScoreCurrent;
      state.driftScoreCurrent = 0.0;
      state.driftMultiplier = 1.0;
      state.driftHoldTimer = 0.0;
    }
  }

  // 5-speed FD3S gearbox & 13B-REW rotary RPM (idle 950 -> redline 8500 RPM)
  const double drivenSpeed = std::abs(state.rearWheelSpeed);
  constexpr std::array<double, 5> kGearTopSpeeds{16.5, 25.0, 34.0, 44.0, 58.0};
  if (input.reverse && newVLong < -0.5) {
    state.gear = 0;  // Reverse
  } else {
    int g = 1;
    for (std::size_t idx = 0; idx < kGearTopSpeeds.size(); ++idx) {
      if (drivenSpeed > kGearTopSpeeds[idx] * 0.88 && g < 5) {
        g = static_cast<int>(idx) + 2;
      }
    }
    state.gear = g;
  }

  const double gearTop =
      (state.gear == 0) ? 14.0 : kGearTopSpeeds[static_cast<std::size_t>(state.gear - 1)];
  const double gearRatioNorm = std::clamp(drivenSpeed / gearTop, 0.0, 1.08);
  const double freeRev = (newSpeed < 1.0) ? (throttle * 4200.0) : (throttle * 650.0);
  const double targetRpm = std::clamp(950.0 + gearRatioNorm * 7400.0 + freeRev, 950.0, 8650.0);
  state.engineRpm = lerp(state.engineRpm, targetRpm, std::clamp(dt * 14.0, 0.0, 1.0));
  state.tireScreechLevel = lerp(state.tireScreechLevel, maxScreech, std::clamp(dt * 16.0, 0.0, 1.0));
}

VehicleState interpolateVehicleState(const VehicleState& prev,
                                     const VehicleState& curr,
                                     double alpha) noexcept {
  const double t = std::clamp(alpha, 0.0, 1.0);
  VehicleState out = curr;
  out.pos = {lerp(prev.pos.x, curr.pos.x, t), lerp(prev.pos.z, curr.pos.z, t)};
  out.vel = {lerp(prev.vel.x, curr.vel.x, t), lerp(prev.vel.z, curr.vel.z, t)};
  out.yaw = lerpAngle(prev.yaw, curr.yaw, t);
  out.yawRate = lerp(prev.yawRate, curr.yawRate, t);
  out.steerAngle = lerp(prev.steerAngle, curr.steerAngle, t);
  out.pitchAngle = lerp(prev.pitchAngle, curr.pitchAngle, t);
  out.rollAngle = lerp(prev.rollAngle, curr.rollAngle, t);
  for (std::size_t i = 0; i < 4; ++i) {
    out.wheelSpin[i] = lerpAngle(prev.wheelSpin[i], curr.wheelSpin[i], t);
  }
  return out;
}

}  // namespace rx7::phys
