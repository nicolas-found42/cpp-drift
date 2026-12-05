#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace drift {

// Coordinates: +X right, +Z forward; positive yaw/steer turn right.
// Wheel order: front left, front right, rear left, rear right.
struct Vec2 {
    double x{};
    double z{};
    constexpr Vec2 operator+(Vec2 b) const { return {x + b.x, z + b.z}; }
    constexpr Vec2 operator-(Vec2 b) const { return {x - b.x, z - b.z}; }
    constexpr Vec2 operator*(double s) const { return {x * s, z * s}; }
    constexpr Vec2 operator/(double s) const { return {x / s, z / s}; }
    constexpr Vec2& operator+=(Vec2 b) { x += b.x; z += b.z; return *this; }
    constexpr Vec2& operator-=(Vec2 b) { x -= b.x; z -= b.z; return *this; }
};
double dot(Vec2 a, Vec2 b);
double length(Vec2 value);
Vec2 forward(double yaw);
Vec2 right(double yaw);
double wrapAngle(double angle);

struct VehicleConfig {
    double mass{1270.0};
    double gravity{9.81};
    double wheelbase{2.425};
    double track{1.46};
    double cgHeight{0.46};
    double frontWeightFraction{0.51};
    double halfWidth{0.88};
    double halfLength{2.14};
    double wheelRadius{0.31};
    double yawInertia{1950.0};
    double friction{1.08};
};

using WheelLoads = std::array<double, 4>;
WheelLoads normalLoads(const VehicleConfig& config, double longitudinalAccel,
                       double lateralAccel);

struct TireSample {
    double slipRatio{};
    double slipAngle{};
    double longitudinalForce{};
    double lateralForce{};
    double utilization{};
};
TireSample evaluateTire(double longitudinalVelocity, double lateralVelocity,
                        double wheelSurfaceSpeed, double normalLoad,
                        double friction = 1.08);

struct Pillar { Vec2 center{}; Vec2 halfExtent{0.7, 0.7}; };
struct Garage {
    double halfWidth{42.0};
    double halfDepth{56.0};
    std::vector<Pillar> pillars;
};
Garage makeGarage();
struct Contact {
    bool hit{};
    Vec2 normal{}; // Points out of the obstacle, toward the car.
    double penetration{};
    Vec2 point{};
};
Contact pillarContact(Vec2 position, double yaw, const VehicleConfig& config,
                       const Pillar& pillar);
std::vector<Contact> wallContacts(Vec2 position, double yaw,
                                  const VehicleConfig& config, const Garage& garage);
// Clips a camera boom from a free-space car-center anchor to the desired eye.
// Inflates pillars by clearance, keeps the endpoint inside the perimeter, and
// stops just before the earliest obstruction. Call after camera smoothing.
Vec2 clipCameraBoom(Vec2 anchor, Vec2 desired, const Garage& garage,
                    double clearance = 0.3);

struct DriverInput {
    double throttle{};
    double brake{};
    double steer{};
    bool handbrake{};
    bool reverse{};
};

struct VehicleState {
    Vec2 position{0.0, -38.0};
    Vec2 velocity{};
    double yaw{};
    double yawRate{};
    double steering{};
    std::array<double, 4> wheelOmega{};
    std::array<double, 4> wheelAngle{};
    WheelLoads loads{};
    std::array<TireSample, 4> tires{};
    double longitudinalAccel{};
    double lateralAccel{};
    double pitch{};
    double roll{};
    double rpm{1050.0};
    int gear{1};
    double driftAngle{};
    double tireSqueal{};
    std::uint64_t collisionCount{};
};

VehicleState resetVehicle(const VehicleConfig& config = {});
void stepVehicle(VehicleState& state, const DriverInput& input,
                 const Garage& garage, const VehicleConfig& config, double dt);
bool isFinite(const VehicleState& state);

// Optional allocation-free observer for tick-driven scoring/telemetry. No window
// or platform dependency enters the physics library through this callback.
using StepObserver = void (*)(const VehicleState& state, double dt, void* context);

// Only this accumulator controls simulation time; rendering never changes physics.
struct Simulation {
    static constexpr double fixedStep = 1.0 / 120.0;
    static constexpr double maxFrameDelta = 0.1;
    static constexpr std::size_t maxStepsPerFrame = 12;
    VehicleConfig config{};
    Garage garage{makeGarage()};
    VehicleState previous{resetVehicle(config)};
    VehicleState current{previous};
    double accumulator{};
    std::uint64_t ticks{};

    void reset();
    std::size_t advance(double frameSeconds, const DriverInput& input,
                        StepObserver observer = nullptr, void* context = nullptr);
    VehicleState interpolated() const;
    double alpha() const;
};

} // namespace drift
