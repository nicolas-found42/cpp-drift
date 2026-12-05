#pragma once

#include <array>
#include <cstdint>
#include <vector>

// Entire public physics API is standard C++: no SDL, Apple, or windowing headers.
namespace drift {

struct Vec2 {
    double x{};
    double z{};
    constexpr Vec2 operator+(Vec2 other) const { return {x + other.x, z + other.z}; }
    constexpr Vec2 operator-(Vec2 other) const { return {x - other.x, z - other.z}; }
    constexpr Vec2 operator-() const { return {-x, -z}; }
    constexpr Vec2 operator*(double value) const { return {x * value, z * value}; }
    constexpr Vec2 operator/(double value) const { return {x / value, z / value}; }
    constexpr Vec2& operator+=(Vec2 value) { x += value.x; z += value.z; return *this; }
    constexpr Vec2& operator-=(Vec2 value) { x -= value.x; z -= value.z; return *this; }
    constexpr Vec2& operator*=(double value) { x *= value; z *= value; return *this; }
};

constexpr double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.z * b.z; }
constexpr double cross(Vec2 a, Vec2 b) { return a.x * b.z - a.z * b.x; }
constexpr Vec2 perpendicular(Vec2 value) { return {-value.z, value.x}; }
double length(Vec2 value);
Vec2 forward(double heading);

struct Config {
    double mass{1280.0};
    double wheelbase{2.425};
    double frontDistance{1.15};
    double rearDistance{1.275};
    double track{1.46};
    double cgHeight{0.46};
    double halfLength{2.14};
    double halfWidth{0.89};
    double wheelRadius{0.31};
    double yawInertia{1950.0};
    double wheelInertia{1.7};
    double friction{1.02};
    double gravity{9.80665};
};

struct WheelState {
    double normalLoad{};
    double slipRatio{};
    double slipAngle{};
    double angularVelocity{};
    double rotationAngle{};
};

struct VehicleState {
    Vec2 position{};
    Vec2 velocity{};
    double heading{};
    double yawRate{};
    double steering{};
    double rpm{950.0};
    double pitch{};
    double roll{};
    std::array<WheelState, 4> wheels{}; // FL, FR, RL, RR. Left is local -Z.
    double driftScore{};
    double driftSeconds{};
    bool drifting{};
    std::uint64_t collisions{};
    std::uint64_t tick{};
    double longitudinalAccel{};
    double lateralAccel{};
    double pitchVelocity{};
    double rollVelocity{};
    int gear{1};
};

struct Controls {
    double throttle{}; // [-1, 1], negative drives reverse.
    double brake{}; // [0, 1]
    double steer{}; // [-1, 1], positive turns toward +Z.
    double handbrake{}; // [0, 1], rear axle only.
};

struct Pillar { Vec2 center{}; Vec2 halfExtents{0.65, 0.65}; };
struct Garage {
    double halfX{44.0};
    double halfZ{30.0};
    std::vector<Pillar> pillars;
};

struct TireSlip { double ratio{}; double angle{}; };
struct Contact {
    bool hit{};
    Vec2 normal{}; // Points out of the obstacle, toward the car.
    double depth{};
    Vec2 point{}; // World-space contact point on the car.
};

Garage makeGarage();
VehicleState initialState(const Config& config = {});
void reset(VehicleState& state, const Config& config = {});
double speed(const VehicleState& state);
std::array<double, 4> normalLoads(double longitudinalAccel, double lateralAccel,
                                  const Config& config = {});
TireSlip tireSlip(double longitudinalVelocity, double lateralVelocity,
                  double wheelSurfaceVelocity);
// Returned force is in tire coordinates: X along the wheel, Z lateral.
Vec2 tireForce(TireSlip slip, double normalLoad, double friction = 1.02);
Contact pillarContact(const VehicleState& state, const Pillar& pillar,
                      const Config& config = {});
std::array<Contact, 4> wallContacts(const VehicleState& state, const Garage& garage,
                                   const Config& config = {});
void resolveCollisions(VehicleState& state, const Garage& garage,
                       const Config& config = {});
void step(VehicleState& state, const Controls& controls, const Garage& garage,
          double dt, const Config& config = {});
VehicleState interpolate(const VehicleState& previous, const VehicleState& current,
                         double alpha);

class FixedStepper {
public:
    static constexpr double fixedStep = 1.0 / 120.0;
    static constexpr double maxFrameDelta = 0.1;
    int advance(double frameSeconds, VehicleState& previous, VehicleState& current,
                const Controls& controls, const Garage& garage,
                const Config& config = {});
    [[nodiscard]] double alpha() const;
    void clear();
private:
    double accumulator_{};
};

} // namespace drift
