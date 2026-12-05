#pragma once
#include "math.hpp"
#include <array>
#include <cstddef>

namespace sim {

struct VehicleParams {
  float mass = 1250.0f;        // FD3S ~ kerb weight
  float yawInertia = 1750.0f;
  float wheelbase = 2.43f;
  float cgToFront = 1.19f;
  float cgToRear = 1.24f;
  float track = 1.46f;
  float cgHeight = 0.46f;
  float frontShare = 0.51f;    // static front weight fraction
  float mu = 1.05f;
  float wheelRadius = 0.315f;
  float halfLength = 2.10f;    // collision OBB
  float halfWidth = 0.88f;
  float maxSpeed = 55.0f;      // m/s, also bounds per-step travel for anti-tunneling
};

struct Input {
  float steer = 0.0f;     // -1 (right) .. +1 (left)
  float throttle = 0.0f;  // 0..1
  float brake = 0.0f;     // 0..1 (acts as reverse below ~0.3 m/s)
  bool handbrake = false;
};

struct Pose {
  float x = 0.0f, y = 0.0f, yaw = 0.0f, steer = 0.0f;
};

class Vehicle {
public:
  static constexpr float kDt = 1.0f / 240.0f; // fixed physics step

  Vehicle() { reset({0.0f, 0.0f}, 0.0f); }

  void reset(Vec2 pos, float yaw);
  void step(const Input& in); // always advances exactly kDt

  const VehicleParams& params() const { return p_; }
  Vec2 pos() const { return pos_; }
  Vec2 vel() const { return vel_; }
  float yaw() const { return yaw_; }
  float yawRate() const { return omega_; }
  float steer() const { return steer_; }
  float speed() const { return len(vel_); }
  float slipAngle() const; // body slip beta, rad
  float rpm() const { return rpm_; }
  int gear() const { return gear_ + 1; }
  bool reversing() const { return reversing_; }
  float rearSlipMetric() const; // 0..1, drives audio + skid marks
  std::array<float, 4> wheelLoads() const { return loads_; } // FL FR RL RR (N)

  void setPos(Vec2 p) { pos_ = p; }
  void setVel(Vec2 v) { vel_ = v; }
  void setYawRate(float w) { omega_ = w; }

  Pose pose() const { return {pos_.x, pos_.y, yaw_, steer_}; }
  Pose prevPose() const { return prev_; }
  Pose interpolated(float alpha) const;

  // Exposed for direct unit testing:
  std::array<float, 4> computeWheelLoads(float aLong, float aLat) const;
  static float tireLateral(float alpha, float fz, float mu);
  static float slipAngleOf(float vLong, float vLat);
  bool finite() const;

private:
  void updateDrivetrain(const Input& u, float vLong, float dt);

  VehicleParams p_{};
  Vec2 pos_{}, vel_{};
  float yaw_ = 0.0f, omega_ = 0.0f, steer_ = 0.0f;
  float aLongF_ = 0.0f, aLatF_ = 0.0f; // filtered accelerations for load transfer
  std::array<float, 4> loads_{};
  std::array<float, 4> slip_{};
  float rpm_ = 900.0f;
  int gear_ = 0;
  float shiftTimer_ = 0.0f;
  bool driveCut_ = false, handbrake_ = false, reversing_ = false;
  unsigned stepCount_ = 0;
  Pose prev_{};
  Vec2 spawn_{};
  float spawnYaw_ = 0.0f;
};

} // namespace sim
