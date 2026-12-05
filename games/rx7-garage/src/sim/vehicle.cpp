#include "sim/vehicle.hpp"
#include <algorithm>
#include <cmath>

namespace sim {

namespace {
constexpr float kIdleRpm = 900.0f;
constexpr float kRedline = 8800.0f;
constexpr std::array<float, 5> kGears{3.48f, 2.02f, 1.39f, 1.00f, 0.76f};
constexpr float kFinalDrive = 4.1f;
// Simplified Pacejka "magic formula" shape coefficients (lateral).
constexpr float kB = 10.0f, kC = 1.9f, kE = 0.9f;
} // namespace

float Vehicle::slipAngleOf(float vLong, float vLat) {
  // +0.4 m/s keeps atan2 smooth and spike-free at zero velocity.
  return std::atan2(vLat, std::abs(vLong) + 0.4f);
}

float Vehicle::tireLateral(float alpha, float fz, float mu) {
  float d = mu * fz;
  float x = kB * alpha;
  return d * std::sin(kC * std::atan(x - kE * (x - std::atan(x))));
}

void Vehicle::reset(Vec2 pos, float yaw) {
  spawn_ = pos;
  spawnYaw_ = yaw;
  pos_ = pos;
  vel_ = {};
  yaw_ = yaw;
  omega_ = 0.0f;
  steer_ = 0.0f;
  aLongF_ = 0.0f;
  aLatF_ = 0.0f;
  loads_ = computeWheelLoads(0.0f, 0.0f);
  slip_ = {};
  rpm_ = kIdleRpm;
  gear_ = 0;
  shiftTimer_ = 0.0f;
  driveCut_ = false;
  handbrake_ = false;
  reversing_ = false;
  stepCount_ = 0;
  prev_ = pose();
}

std::array<float, 4> Vehicle::computeWheelLoads(float aLong, float aLat) const {
  const float mg = p_.mass * kGravity;
  const float dLong = p_.mass * aLong * p_.cgHeight / p_.wheelbase;
  const float dLatF = p_.mass * aLat * p_.cgHeight / p_.track * 0.55f;
  const float dLatR = p_.mass * aLat * p_.cgHeight / p_.track * 0.45f;
  const float sf = mg * p_.frontShare * 0.5f;
  const float sr = mg * (1.0f - p_.frontShare) * 0.5f;
  // +aLong (accelerating) shifts load rearward; +aLat (left) shifts load rightward.
  std::array<float, 4> w{
      sf - dLong * 0.5f - dLatF * 0.5f,
      sf - dLong * 0.5f + dLatF * 0.5f,
      sr + dLong * 0.5f - dLatR * 0.5f,
      sr + dLong * 0.5f + dLatR * 0.5f};
  float sum = 0.0f;
  for (std::size_t i = 0; i < 4; ++i) {
    if (!std::isfinite(w[i]) || w[i] < 40.0f) w[i] = 40.0f; // clamp lift-off / NaN
    sum += w[i];
  }
  const float k = mg / sum; // renormalize: total normal load is exactly m*g
  for (std::size_t i = 0; i < 4; ++i) w[i] *= k;
  return w;
}

float Vehicle::slipAngle() const {
  Vec2 f{std::cos(yaw_), std::sin(yaw_)};
  Vec2 l{-f.y, f.x};
  return slipAngleOf(dot(vel_, f), dot(vel_, l));
}

float Vehicle::rearSlipMetric() const {
  float a = std::max(std::abs(slip_[2]), std::abs(slip_[3]));
  float m = clampf((a - 0.10f) * 2.2f, 0.0f, 1.0f) * clampf(speed() / 8.0f, 0.0f, 1.0f);
  if (handbrake_) m += 0.35f * clampf(speed() / 6.0f, 0.0f, 1.0f);
  return clampf(m, 0.0f, 1.0f);
}

Pose Vehicle::interpolated(float alpha) const {
  return {lerpf(prev_.x, pos_.x, alpha), lerpf(prev_.y, pos_.y, alpha),
          lerpAngle(prev_.yaw, yaw_, alpha), lerpf(prev_.steer, steer_, alpha)};
}

bool Vehicle::finite() const {
  return std::isfinite(pos_.x) && std::isfinite(pos_.y) && std::isfinite(vel_.x) &&
         std::isfinite(vel_.y) && std::isfinite(yaw_) && std::isfinite(omega_) &&
         std::isfinite(steer_) && std::isfinite(rpm_);
}

void Vehicle::updateDrivetrain(const Input& u, float vLong, float dt) {
  shiftTimer_ = std::max(0.0f, shiftTimer_ - dt);
  float wheelRps = std::abs(vLong) / (2.0f * kPi * p_.wheelRadius);
  float rpmSpeed = wheelRps * kGears[static_cast<std::size_t>(gear_)] * kFinalDrive * 60.0f;
  if (shiftTimer_ <= 0.0f) {
    if (rpmSpeed > 8000.0f && gear_ < 4) { ++gear_; shiftTimer_ = 0.25f; }
    else if (rpmSpeed < 3400.0f && gear_ > 0) { --gear_; shiftTimer_ = 0.25f; }
  }
  rpmSpeed = wheelRps * kGears[static_cast<std::size_t>(gear_)] * kFinalDrive * 60.0f;
  float clutch = clampf(std::abs(vLong) / 5.0f, 0.0f, 1.0f);
  float target = std::max(kIdleRpm, lerpf(kIdleRpm + u.throttle * 2500.0f, rpmSpeed, clutch));
  reversing_ = vLong < -0.3f;
  if (reversing_) target = kIdleRpm + u.brake * 2200.0f;
  driveCut_ = target > kRedline && (stepCount_ % 8u) < 4u; // deterministic limiter flutter
  target = std::min(target, kRedline + 100.0f);
  rpm_ += (target - rpm_) * clampf(dt / 0.06f, 0.0f, 1.0f);
}

void Vehicle::step(const Input& in) {
  prev_ = pose();
  const float dt = kDt;
  Input u{clampf(in.steer, -1.0f, 1.0f), clampf(in.throttle, 0.0f, 1.0f),
          clampf(in.brake, 0.0f, 1.0f), in.handbrake};
  handbrake_ = u.handbrake;
  ++stepCount_;

  const float spd = len(vel_);
  const float maxSteer = lerpf(0.55f, 0.16f, clampf(spd / 38.0f, 0.0f, 1.0f));
  const float steerTarget = u.steer * maxSteer;
  const float slew = 3.2f * dt;
  steer_ += clampf(steerTarget - steer_, -slew, slew);

  Vec2 f{std::cos(yaw_), std::sin(yaw_)};
  Vec2 l{-f.y, f.x};
  const float vLong = dot(vel_, f);

  // Engine force: torque-limited at low speed, power-limited above.
  float engine = std::min(9500.0f, 190000.0f / std::max(spd, 4.0f));
  if (driveCut_) engine *= 0.15f;
  const float lowBlend = clampf(spd / 2.0f, 0.0f, 1.0f);
  const bool reverseReq = u.brake > 0.0f && vLong < 0.3f;

  Vec2 totalF{};
  float moment = 0.0f;
  const std::array<float, 4> ax{p_.cgToFront, p_.cgToFront, -p_.cgToRear, -p_.cgToRear};
  const std::array<float, 4> side{p_.track * 0.5f, -p_.track * 0.5f,
                                  p_.track * 0.5f, -p_.track * 0.5f};

  for (std::size_t i = 0; i < 4; ++i) {
    const bool front = i < 2;
    const float delta = front ? steer_ : 0.0f;
    Vec2 r = f * ax[i] + l * side[i];
    Vec2 vw = vel_ + perp(r) * omega_;
    Vec2 wf = rotated(f, delta), wl = rotated(l, delta);
    float wLong = dot(vw, wf), wLat = dot(vw, wl);
    float alpha = slipAngleOf(wLong, wLat);
    slip_[i] = alpha;

    float mu = p_.mu;
    if (!front && u.handbrake) mu *= 0.55f; // locked rear axle sheds grip
    float fz = loads_[i];
    float cap = mu * fz;

    float fxReq = 0.0f;
    const float stopScale = clampf(std::abs(wLong) / 0.3f, 0.0f, 1.0f);
    if (!front) {
      if (reverseReq) fxReq = -4200.0f * u.brake;
      else fxReq = u.throttle * engine * 0.5f;
      if (u.handbrake) fxReq = -std::copysign(8000.0f * stopScale, wLong);
      else if (u.brake > 0.0f && !reverseReq)
        fxReq -= std::copysign(u.brake * 13000.0f * 0.2f * stopScale, wLong);
    } else if (u.brake > 0.0f && !reverseReq) {
      fxReq = -std::copysign(u.brake * 13000.0f * 0.3f * stopScale, wLong);
    }
    float fx = clampf(fxReq, -cap, cap);
    // Friction ellipse: longitudinal demand steals lateral grip -> power oversteer.
    float avail = std::sqrt(std::max(cap * cap - fx * fx, 0.0f));
    float fyReq = -tireLateral(alpha, fz, mu);
    float fy = avail * std::tanh(fyReq / std::max(avail, 1.0f));
    fy *= lowBlend; // smooth zero-velocity behavior

    Vec2 fw = wf * fx + wl * fy;
    totalF += fw;
    moment += cross(r, fw);
  }

  totalF -= vel_ * (0.45f * spd + 14.0f); // aero drag + rolling resistance
  const float low = 1.0f - lowBlend;
  totalF -= vel_ * (600.0f * low);
  moment -= omega_ * (1100.0f + 1500.0f * low); // yaw damping
  const float beta = slipAngleOf(vLong, dot(vel_, l));
  moment += beta * 2200.0f * clampf(spd / 12.0f, 0.0f, 1.0f); // self-aligning stability

  Vec2 a = totalF / p_.mass;
  vel_ += a * dt;
  omega_ += (moment / p_.yawInertia) * dt;
  float s2 = len(vel_);
  if (s2 > p_.maxSpeed) vel_ = vel_ * (p_.maxSpeed / s2);
  omega_ = clampf(omega_, -6.0f, 6.0f);
  pos_ += vel_ * dt;
  yaw_ = std::remainder(yaw_ + omega_ * dt, 2.0f * kPi);

  if (len(vel_) < 0.08f && u.throttle < 0.02f && u.brake < 0.02f && !u.handbrake) {
    vel_ = {};
    omega_ = 0.0f;
  }

  aLongF_ += (dot(a, f) - aLongF_) * clampf(dt / 0.10f, 0.0f, 1.0f);
  aLatF_ += (dot(a, l) - aLatF_) * clampf(dt / 0.10f, 0.0f, 1.0f);
  loads_ = computeWheelLoads(aLongF_, aLatF_);
  updateDrivetrain(u, vLong, dt);

  if (!finite()) reset(spawn_, spawnYaw_); // defensive: never propagate NaN
}

} // namespace sim
