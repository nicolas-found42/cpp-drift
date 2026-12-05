#pragma once

#include "physics/collision.hpp"
#include "physics/garage_map.hpp"
#include "physics/math.hpp"

#include <array>

namespace rx7::phys {

enum class WheelId : std::size_t {
  FL = 0,
  FR = 1,
  RL = 2,
  RR = 3,
};

struct ControlInput {
  double throttle{0.0};   // [0, 1]
  double brake{0.0};      // [0, 1]
  double steer{0.0};      // [-1 = right, +1 = left]
  bool handbrake{false};
  bool reverse{false};
};

struct VehicleParams {
  double mass{1280.0};            // FD3S Mazda RX-7 curb weight (kg)
  double gravity{9.81};           // m/s^2
  double wheelbase{2.426};        // m (a + b)
  double cgToFront{1.213};        // 50:50 static weight balance
  double cgToRear{1.213};
  double trackWidth{1.460};       // m
  double cgHeight{0.48};          // m
  double yawInertia{1950.0};      // kg*m^2
  double halfWidth{0.88};         // collision OBB half-width
  double halfLength{2.14};        // collision OBB half-length
  double wheelRadius{0.315};      // m
  double maxSteerAngle{0.64};     // ~36.7 deg drift lock
  double steerRate{4.8};          // rad/s steering actuator
  double frontRollShare{0.52};    // front lateral load transfer share
  double rearRollShare{0.48};     // rear lateral load transfer share
  double maxDriveForce{8600.0};   // rear wheel peak thrust (tuned 13B-REW)
  double maxBrakeForce{12800.0};  // total brake force
  double aeroDrag{0.34};          // N / (m/s)^2
  double rollingResist{185.0};    // N
};

struct WheelLoads {
  // Ordered FL, FR, RL, RR (Newtons)
  std::array<double, 4> n{0.0, 0.0, 0.0, 0.0};

  [[nodiscard]] double total() const noexcept { return n[0] + n[1] + n[2] + n[3]; }
  [[nodiscard]] double frontAxle() const noexcept { return n[0] + n[1]; }
  [[nodiscard]] double rearAxle() const noexcept { return n[2] + n[3]; }
  [[nodiscard]] double leftSide() const noexcept { return n[0] + n[2]; }
  [[nodiscard]] double rightSide() const noexcept { return n[1] + n[3]; }
};

struct TireForces {
  double fx{0.0};         // Longitudinal tire force in wheel frame (N)
  double fy{0.0};         // Lateral tire force in wheel frame (+right of wheel, N)
  double slipAngle{0.0};  // rad
  double slipRatio{0.0};  // dimensionless
  double slipIntensity{0.0}; // [0, 1] for audio & skid marks
};

struct VehicleState {
  Vec2 pos{0.0, 28.0};
  Vec2 vel{0.0, 0.0};
  double yaw{0.0};
  double yawRate{0.0};
  double steerAngle{0.0};

  // Filtered body accelerations in local car frame (+forward, +right)
  double accelLong{0.0};
  double accelLat{0.0};

  // Visual body suspension response (rad)
  double pitchAngle{0.0};
  double rollAngle{0.0};

  // Wheel rotation angles (rad) and rear wheel surface speed (m/s)
  std::array<double, 4> wheelSpin{0.0, 0.0, 0.0, 0.0};
  double rearWheelSpeed{0.0};

  WheelLoads wheelLoads{};
  std::array<TireForces, 4> lastTires{};

  // Telemetry & gameplay
  double speedKmh{0.0};
  double bodySlipDeg{0.0};
  double engineRpm{1000.0};
  int gear{1};
  bool braking{false};
  bool drifting{false};
  double driftScoreCurrent{0.0};
  double driftScoreTotal{0.0};
  double driftMultiplier{1.0};
  double driftHoldTimer{0.0};
  double lastImpactSpeed{0.0};
  double tireScreechLevel{0.0};
};

// Pure weight-transfer solver:
// Guarantees non-negative finite loads and exact conservation sum(n) == m * g.
[[nodiscard]] WheelLoads computeWheelLoads(const VehicleParams& p,
                                           double accelLong,
                                           double accelLat) noexcept;

// Smooth low-speed-safe Pacejka-style tire force model with friction-circle saturation.
[[nodiscard]] TireForces computeTireForces(double vLong,
                                           double vLat,
                                           double wheelSurfaceSpeed,
                                           double normalLoad,
                                           double driveForceRequest,
                                           double brakeForceRequest,
                                           bool isRear,
                                           bool handbrake) noexcept;

void resetVehicle(VehicleState& state, const VehicleParams& params, const GarageMap& map) noexcept;

void stepVehicle(VehicleState& state,
                 const ControlInput& input,
                 const VehicleParams& params,
                 const GarageMap& map,
                 double dt) noexcept;

[[nodiscard]] VehicleState interpolateVehicleState(const VehicleState& prev,
                                                   const VehicleState& curr,
                                                   double alpha) noexcept;

}  // namespace rx7::phys
