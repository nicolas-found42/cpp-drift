#include "drift/physics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace drift {
namespace {
constexpr double pi = std::numbers::pi_v<double>;
constexpr double lowSpeed = 1.5;
constexpr double skin = 1.0e-6;

double finiteOrZero(double value) { return std::isfinite(value) ? value : 0.0; }
double sign(double value) { return (value > 1.0e-9) ? 1.0 : ((value < -1.0e-9) ? -1.0 : 0.0); }
double moveTowardZero(double value, double amount) {
    return sign(value) * std::max(0.0, std::abs(value) - amount);
}
double wrap(double angle) { return std::remainder(angle, 2.0 * pi); }
Vec2 wheelOffset(std::size_t index, const Config& config) {
    return {index < 2U ? config.frontDistance : -config.rearDistance,
            (index % 2U == 0U ? -0.5 : 0.5) * config.track};
}
Vec2 support(const VehicleState& state, Vec2 direction, const Config& config) {
    const Vec2 f = forward(state.heading);
    const Vec2 r = perpendicular(f);
    return f * (sign(dot(direction, f)) * config.halfLength)
           + r * (sign(dot(direction, r)) * config.halfWidth);
}
void applyContact(VehicleState& state, const Contact& contact, const Config& config) {
    if (!contact.hit) { return; }
    const Vec2 arm = contact.point - state.position;
    state.position += contact.normal * (contact.depth + skin);
    Vec2 pointVelocity = state.velocity + perpendicular(arm) * state.yawRate;
    const double into = dot(pointVelocity, contact.normal);
    if (into >= 0.0) { return; }
    const double angularNormal = cross(arm, contact.normal);
    const double inverseMass = 1.0 / config.mass;
    const double denominator = inverseMass + angularNormal * angularNormal / config.yawInertia;
    const double restitution = into < -1.0 ? 0.08 : 0.0;
    const double impulse = -(1.0 + restitution) * into / denominator;
    state.velocity += contact.normal * (impulse * inverseMass);
    state.yawRate += angularNormal * impulse / config.yawInertia;
    const Vec2 tangent = perpendicular(contact.normal);
    pointVelocity = state.velocity + perpendicular(arm) * state.yawRate;
    const double angularTangent = cross(arm, tangent);
    const double frictionDenominator = inverseMass + angularTangent * angularTangent / config.yawInertia;
    const double tangentImpulse = std::clamp(-dot(pointVelocity, tangent) / frictionDenominator,
                                             -0.25 * impulse, 0.25 * impulse);
    state.velocity += tangent * (tangentImpulse * inverseMass);
    state.yawRate += angularTangent * tangentImpulse / config.yawInertia;
    if (into < -0.7) { ++state.collisions; }
}
bool finiteState(const VehicleState& state) {
    return std::isfinite(state.position.x) && std::isfinite(state.position.z)
        && std::isfinite(state.velocity.x) && std::isfinite(state.velocity.z)
        && std::isfinite(state.heading) && std::isfinite(state.yawRate);
}
} // namespace

double length(Vec2 value) { return std::hypot(value.x, value.z); }
Vec2 forward(double heading) { return {std::cos(heading), std::sin(heading)}; }
double speed(const VehicleState& state) { return length(state.velocity); }

Garage makeGarage() {
    Garage garage;
    constexpr std::array<double, 5> xs{-28.0, -14.0, 0.0, 14.0, 28.0};
    for (const double x : xs) {
        garage.pillars.push_back({{x, -16.0}, {0.65, 0.65}});
        garage.pillars.push_back({{x, 16.0}, {0.65, 0.65}});
    }
    return garage;
}

std::array<double, 4> normalLoads(double longitudinalAccel, double lateralAccel,
                                  const Config& config) {
    // Quasi-static longitudinal and lateral moments. Clamp accelerations before
    // arithmetic to make even corrupted telemetry finite. Renormalizing the
    // clamped loads conserves exactly one vehicle weight.
    const double ax = std::clamp(finiteOrZero(longitudinalAccel), -1000.0, 1000.0);
    const double az = std::clamp(finiteOrZero(lateralAccel), -1000.0, 1000.0);
    const double weight = config.mass * config.gravity;
    const double frontFraction = config.rearDistance / config.wheelbase;
    const double rearFraction = 1.0 - frontFraction;
    const double longitudinal = config.mass * ax * config.cgHeight / config.wheelbase;
    const double lateral = config.mass * az * config.cgHeight / config.track;
    const double front = weight * frontFraction - longitudinal;
    const double rear = weight - front;
    std::array<double, 4> loads{
        0.5 * front + lateral * frontFraction,
        0.5 * front - lateral * frontFraction,
        0.5 * rear + lateral * rearFraction,
        0.5 * rear - lateral * rearFraction
    };
    double total = 0.0;
    for (double& load : loads) { load = std::max(0.0, load); total += load; }
    if (total <= std::numeric_limits<double>::min()) { loads.fill(weight * 0.25); return loads; }
    for (double& load : loads) { load *= weight / total; }
    // Correct rounding in a loaded wheel without introducing negative loads.
    const double sum = loads[0] + loads[1] + loads[2] + loads[3];
    const auto largest = std::max_element(loads.begin(), loads.end());
    *largest += weight - sum;
    return loads;
}

VehicleState initialState(const Config& config) {
    VehicleState state;
    state.position = {-28.0, 0.0};
    const auto loads = normalLoads(0.0, 0.0, config);
    for (std::size_t i = 0; i < state.wheels.size(); ++i) { state.wheels[i].normalLoad = loads[i]; }
    return state;
}
void reset(VehicleState& state, const Config& config) { state = initialState(config); }

TireSlip tireSlip(double longitudinalVelocity, double lateralVelocity,
                  double wheelSurfaceVelocity) {
    const double longitudinal = finiteOrZero(longitudinalVelocity);
    const double lateral = finiteOrZero(lateralVelocity);
    const double surface = finiteOrZero(wheelSurfaceVelocity);
    const double reference = std::hypot(longitudinal, lowSpeed);
    return {std::clamp((surface - longitudinal) / reference, -50.0, 50.0),
            std::atan2(lateral, reference)};
}

Vec2 tireForce(TireSlip slip, double normalLoad, double friction) {
    const double load = std::max(0.0, finiteOrZero(normalLoad));
    const double mu = std::max(0.0, finiteOrZero(friction));
    const double ratio = std::clamp(finiteOrZero(slip.ratio), -50.0, 50.0);
    const double angle = std::clamp(finiteOrZero(slip.angle), -1.55, 1.55);
    const Vec2 demand{10.0 * ratio, -7.0 * std::tan(angle)};
    const double amount = length(demand);
    if (amount < 1.0e-12 || load == 0.0) { return {}; }
    // A continuous combined-slip brush approximation: one friction circle,
    // peak at normalized slip 1, then a smooth 20% sliding-grip falloff.
    const double excess = std::max(0.0, amount - 1.0);
    const double grip = amount <= 1.0 ? std::sin(0.5 * pi * amount)
                                      : 0.8 + 0.2 * std::exp(-0.55 * excess * excess);
    return demand * (load * mu * grip / amount);
}

Contact pillarContact(const VehicleState& state, const Pillar& pillar, const Config& config) {
    const Vec2 f = forward(state.heading);
    const Vec2 r = perpendicular(f);
    const std::array<Vec2, 4> axes{f, r, Vec2{1.0, 0.0}, Vec2{0.0, 1.0}};
    const Vec2 offset = state.position - pillar.center;
    Contact contact{true, {}, std::numeric_limits<double>::max(), {}};
    for (const Vec2 axis : axes) {
        const double carRadius = config.halfLength * std::abs(dot(f, axis))
                                 + config.halfWidth * std::abs(dot(r, axis));
        const double boxRadius = pillar.halfExtents.x * std::abs(axis.x)
                                 + pillar.halfExtents.z * std::abs(axis.z);
        const double separation = dot(offset, axis);
        const double overlap = carRadius + boxRadius - std::abs(separation);
        if (overlap <= 0.0) { return {}; }
        if (overlap < contact.depth) {
            contact.depth = overlap;
            contact.normal = axis * (separation < 0.0 ? -1.0 : 1.0);
        }
    }
    // Closest obstacle point, projected onto the oriented car, retains the
    // off-center moment arm for corner impacts rather than bouncing its center.
    const Vec2 nearest{
        std::clamp(state.position.x, pillar.center.x - pillar.halfExtents.x,
                   pillar.center.x + pillar.halfExtents.x),
        std::clamp(state.position.z, pillar.center.z - pillar.halfExtents.z,
                   pillar.center.z + pillar.halfExtents.z)
    };
    const Vec2 local = nearest - state.position;
    contact.point = state.position + f * std::clamp(dot(local, f), -config.halfLength, config.halfLength)
                    + r * std::clamp(dot(local, r), -config.halfWidth, config.halfWidth);
    return contact;
}

std::array<Contact, 4> wallContacts(const VehicleState& state, const Garage& garage,
                                   const Config& config) {
    const Vec2 f = forward(state.heading);
    const Vec2 r = perpendicular(f);
    const double extentX = std::abs(f.x) * config.halfLength + std::abs(r.x) * config.halfWidth;
    const double extentZ = std::abs(f.z) * config.halfLength + std::abs(r.z) * config.halfWidth;
    const std::array<double, 4> depths{state.position.x + extentX - garage.halfX,
                                     -state.position.x + extentX - garage.halfX,
                                     state.position.z + extentZ - garage.halfZ,
                                     -state.position.z + extentZ - garage.halfZ};
    const std::array<Vec2, 4> normals{Vec2{-1.0, 0.0}, Vec2{1.0, 0.0},
                                      Vec2{0.0, -1.0}, Vec2{0.0, 1.0}};
    std::array<Contact, 4> contacts{};
    for (std::size_t i = 0; i < contacts.size(); ++i) {
        if (depths[i] > 0.0) {
            contacts[i] = {true, normals[i], depths[i], state.position + support(state, -normals[i], config)};
        }
    }
    return contacts;
}

void resolveCollisions(VehicleState& state, const Garage& garage, const Config& config) {
    for (int iteration = 0; iteration < 8; ++iteration) {
        bool found = false;
        for (const Pillar& pillar : garage.pillars) {
            const Contact contact = pillarContact(state, pillar, config);
            if (contact.hit) { applyContact(state, contact, config); found = true; }
        }
        for (std::size_t wall = 0; wall < 4U; ++wall) {
            const Contact contact = wallContacts(state, garage, config)[wall];
            if (contact.hit) { applyContact(state, contact, config); found = true; }
        }
        if (!found) { break; }
    }
}

void step(VehicleState& state, const Controls& raw, const Garage& garage,
          double dt, const Config& config) {
    if (!std::isfinite(dt) || dt <= 0.0) { return; }
    if (!finiteState(state)) { reset(state, config); return; }
    dt = std::min(dt, FixedStepper::maxFrameDelta);
    const Controls controls{std::clamp(finiteOrZero(raw.throttle), -1.0, 1.0),
                            std::clamp(finiteOrZero(raw.brake), 0.0, 1.0),
                            std::clamp(finiteOrZero(raw.steer), -1.0, 1.0),
                            std::clamp(finiteOrZero(raw.handbrake), 0.0, 1.0)};
    // In addition to the public 120 Hz fixed step, tire/wheel integration and
    // collision motion use deterministic microsteps, targeting at most 12 cm
    // of predicted support-point motion per query, including yaw. This is well
    // below the car's narrowest diameter, including thin pillars. The 8192-step
    // guard bounds work even for nonsensical external velocities.
    const double cornerRadius = std::hypot(config.halfLength, config.halfWidth);
    const double motion = speed(state) + std::abs(state.yawRate) * cornerRadius + 25.0 * dt;
    const double desiredSteps = std::max(dt / 0.0007, dt * motion / 0.12);
    const int microsteps = static_cast<int>(std::clamp(std::ceil(desiredSteps), 1.0, 8192.0));
    const double h = dt / static_cast<double>(microsteps);
    resolveCollisions(state, garage, config);
    for (int micro = 0; micro < microsteps; ++micro) {
        const Vec2 f = forward(state.heading);
        const Vec2 r = perpendicular(f);
        const double magnitude = speed(state);
        const double targetSteer = controls.steer * (0.76 / (1.0 + magnitude / 90.0));
        const double steeringChange = std::clamp(targetSteer - state.steering, -3.8 * h, 3.8 * h);
        state.steering += steeringChange;
        const double longitudinal = dot(state.velocity, f);
        const double rearAngular = 0.5 * (state.wheels[2].angularVelocity + state.wheels[3].angularVelocity);
        const double absoluteSpeed = std::abs(longitudinal);
        state.gear = absoluteSpeed < 11.0 ? 1 : absoluteSpeed < 19.0 ? 2 : absoluteSpeed < 29.0 ? 3
                                      : absoluteSpeed < 40.0 ? 4 : 5;
        constexpr std::array<double, 5> ratios{3.0, 2.0, 1.42, 1.0, 0.82};
        const double ratio = ratios[static_cast<std::size_t>(state.gear - 1)];
        if (controls.throttle < -0.01 || longitudinal < -0.5) { state.gear = -1; }
        const double drivelineRpm = std::abs(rearAngular) * ratio * 4.1 * 60.0 / (2.0 * pi);
        state.rpm += (std::max(950.0, std::min(8800.0, drivelineRpm)) - state.rpm) * (1.0 - std::exp(-h * 16.0));
        const double limiter = std::clamp((8650.0 - drivelineRpm) / 650.0, 0.0, 1.0);
        const double torqueCurve = 0.86 + 0.14 * std::sin(std::clamp(state.rpm / 8500.0, 0.0, 1.0) * pi);
        const double engineTorque = 285.0 * torqueCurve * ratio * 4.1 * 0.86 * controls.throttle * limiter;
        const auto loads = normalLoads(state.longitudinalAccel, state.lateralAccel, config);
        Vec2 force{};
        double moment = -135.0 * state.yawRate;
        for (std::size_t i = 0; i < state.wheels.size(); ++i) {
            WheelState& wheel = state.wheels[i];
            wheel.normalLoad = loads[i];
            const Vec2 local = wheelOffset(i, config);
            const Vec2 arm = f * local.x + r * local.z;
            const Vec2 wheelForward = forward(state.heading + (i < 2U ? state.steering : 0.0));
            const Vec2 wheelRight = perpendicular(wheelForward);
            const Vec2 pointVelocity = state.velocity + perpendicular(arm) * state.yawRate;
            const TireSlip slip = tireSlip(dot(pointVelocity, wheelForward), dot(pointVelocity, wheelRight),
                                           wheel.angularVelocity * config.wheelRadius);
            wheel.slipRatio = slip.ratio;
            wheel.slipAngle = slip.angle;
            const Vec2 localForce = tireForce(slip, wheel.normalLoad, config.friction);
            const Vec2 worldForce = wheelForward * localForce.x + wheelRight * localForce.z;
            force += worldForce;
            moment += cross(arm, worldForce);
            const double differential = i >= 2U ? -4.0 * (wheel.angularVelocity - rearAngular) : 0.0;
            const double drive = i >= 2U ? 0.5 * engineTorque + differential : 0.0;
            wheel.angularVelocity += (drive - localForce.x * config.wheelRadius
                                       - 0.05 * wheel.angularVelocity) * h / config.wheelInertia;
            const double brakeTorque = controls.brake * (i < 2U ? 1250.0 : 920.0)
                                        + (i >= 2U ? controls.handbrake * 1900.0 : 0.0);
            wheel.angularVelocity = moveTowardZero(wheel.angularVelocity, brakeTorque * h / config.wheelInertia);
            wheel.rotationAngle = wrap(wheel.rotationAngle + wheel.angularVelocity * h);
        }
        if (magnitude > 1.0e-9) {
            const double resistance = 0.38 * magnitude * magnitude + 32.0 * std::tanh(magnitude * 3.0);
            force -= state.velocity * (resistance / magnitude);
        }
        const Vec2 acceleration = force / config.mass;
        const double loadResponse = 1.0 - std::exp(-h * 13.0);
        state.longitudinalAccel += (dot(acceleration, f) - state.longitudinalAccel) * loadResponse;
        state.lateralAccel += (dot(acceleration, r) - state.lateralAccel) * loadResponse;
        state.velocity += acceleration * h;
        state.yawRate += moment * h / config.yawInertia;
        state.position += state.velocity * h;
        state.heading = wrap(state.heading + state.yawRate * h);
        resolveCollisions(state, garage, config);
        const double pitchTarget = std::clamp(state.longitudinalAccel * 0.009, -0.12, 0.12);
        const double rollTarget = std::clamp(-state.lateralAccel * 0.012, -0.14, 0.14);
        state.pitchVelocity += ((pitchTarget - state.pitch) * 95.0 - state.pitchVelocity * 16.0) * h;
        state.rollVelocity += ((rollTarget - state.roll) * 95.0 - state.rollVelocity * 16.0) * h;
        state.pitch += state.pitchVelocity * h;
        state.roll += state.rollVelocity * h;
    }
    if (std::abs(controls.throttle) < 0.001 && speed(state) < 0.055 && std::abs(state.yawRate) < 0.03) {
        state.velocity = {};
        state.yawRate = 0.0;
        for (WheelState& wheel : state.wheels) { wheel.angularVelocity = 0.0; wheel.slipRatio = 0.0; wheel.slipAngle = 0.0; }
    }
    const Vec2 f = forward(state.heading);
    const double slipAngle = std::atan2(dot(state.velocity, perpendicular(f)), std::abs(dot(state.velocity, f)) + 0.4);
    state.drifting = speed(state) > 4.0 && dot(state.velocity, f) > 1.0
                     && std::abs(slipAngle) > 0.11 && std::abs(slipAngle) < 1.3;
    if (state.drifting) {
        state.driftScore += dt * speed(state) * std::abs(slipAngle) * 22.0;
        state.driftSeconds += dt;
    }
    ++state.tick;
}

VehicleState interpolate(const VehicleState& previous, const VehicleState& current, double alpha) {
    const double amount = std::clamp(finiteOrZero(alpha), 0.0, 1.0);
    VehicleState state = current;
    state.position = previous.position * (1.0 - amount) + current.position * amount;
    state.velocity = previous.velocity * (1.0 - amount) + current.velocity * amount;
    state.heading = wrap(previous.heading + wrap(current.heading - previous.heading) * amount);
    state.steering = std::lerp(previous.steering, current.steering, amount);
    state.pitch = std::lerp(previous.pitch, current.pitch, amount);
    state.roll = std::lerp(previous.roll, current.roll, amount);
    state.rpm = std::lerp(previous.rpm, current.rpm, amount);
    for (std::size_t i = 0; i < state.wheels.size(); ++i) {
        state.wheels[i].rotationAngle = wrap(previous.wheels[i].rotationAngle
            + wrap(current.wheels[i].rotationAngle - previous.wheels[i].rotationAngle) * amount);
    }
    return state;
}

int FixedStepper::advance(double frameSeconds, VehicleState& previous, VehicleState& current,
                          const Controls& controls, const Garage& garage, const Config& config) {
    accumulator_ += std::clamp(finiteOrZero(frameSeconds), 0.0, maxFrameDelta);
    int count = 0;
    while (accumulator_ + 1.0e-12 >= fixedStep && count < 12) {
        previous = current;
        step(current, controls, garage, fixedStep, config);
        accumulator_ = std::max(0.0, accumulator_ - fixedStep);
        ++count;
    }
    return count;
}
double FixedStepper::alpha() const { return std::clamp(accumulator_ / fixedStep, 0.0, 1.0); }
void FixedStepper::clear() { accumulator_ = 0.0; }
} // namespace drift
