#include <drift/physics.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace drift {
namespace {
constexpr double pi = std::numbers::pi_v<double>;
constexpr double twoPi = 2.0 * pi;

double finiteOr(double value, double fallback = 0.0) {
    return std::isfinite(value) ? value : fallback;
}

double bounded(double value, double low, double high) {
    return std::clamp(finiteOr(value), low, high);
}

double approach(double value, double target, double maximumChange) {
    return value + std::clamp(target - value, -maximumChange, maximumChange);
}

double yawCross(Vec2 offset, Vec2 force) {
    return offset.z * force.x - offset.x * force.z;
}

Vec2 pointVelocity(Vec2 linear, double yawRate, Vec2 offset) {
    return linear + Vec2{yawRate * offset.z, -yawRate * offset.x};
}

double projectionRadius(Vec2 axis, double yaw, const VehicleConfig& config) {
    return config.halfWidth * std::abs(dot(right(yaw), axis))
         + config.halfLength * std::abs(dot(forward(yaw), axis));
}

Vec2 supportPoint(Vec2 center, double yaw, const VehicleConfig& config, Vec2 axis) {
    const Vec2 lateral = right(yaw);
    const Vec2 longitudinal = forward(yaw);
    const auto side = [](double projection) {
        if (std::abs(projection) < 1.0e-10) {
            return 0.0;
        }
        return std::copysign(1.0, projection);
    };
    return center + lateral * (config.halfWidth * side(dot(lateral, axis)))
                  + longitudinal * (config.halfLength * side(dot(longitudinal, axis)));
}

bool resolveContact(VehicleState& state, const Contact& contact,
                    const VehicleConfig& config) {
    if (!contact.hit) {
        return false;
    }
    const Vec2 offset = contact.point - state.position;
    state.position += contact.normal * (contact.penetration + 1.0e-6);
    const double normalSpeed = dot(pointVelocity(state.velocity, state.yawRate, offset),
                                   contact.normal);
    if (normalSpeed >= 0.0) {
        return contact.penetration > 0.03;
    }
    const double normalLever = yawCross(offset, contact.normal);
    const double inverseMass = 1.0 / config.mass;
    const double inverseInertia = 1.0 / config.yawInertia;
    const double impulse = -(1.08 * normalSpeed)
        / (inverseMass + normalLever * normalLever * inverseInertia);
    state.velocity += contact.normal * (impulse * inverseMass);
    state.yawRate += normalLever * impulse * inverseInertia;

    const Vec2 tangent{-contact.normal.z, contact.normal.x};
    const double tangentLever = yawCross(offset, tangent);
    const double tangentSpeed = dot(pointVelocity(state.velocity, state.yawRate, offset), tangent);
    const double tangentImpulse = std::clamp(
        -tangentSpeed / (inverseMass + tangentLever * tangentLever * inverseInertia),
        -0.24 * impulse, 0.24 * impulse);
    state.velocity += tangent * (tangentImpulse * inverseMass);
    state.yawRate += tangentLever * tangentImpulse * inverseInertia;
    return normalSpeed < -0.15 || contact.penetration > 0.03;
}

bool resolveGarage(VehicleState& state, const Garage& garage, const VehicleConfig& config) {
    bool impacted = false;
    // Recompute after each translation. This also resolves two simultaneous wall contacts.
    for (std::size_t iteration = 0; iteration < 8; ++iteration) {
        bool separated = true;
        const auto walls = wallContacts(state.position, state.yaw, config, garage);
        for (const Contact& contact : walls) {
            separated = false;
            impacted = resolveContact(state, contact, config) || impacted;
        }
        for (const Pillar& pillar : garage.pillars) {
            const Contact contact = pillarContact(state.position, state.yaw, config, pillar);
            if (contact.hit) {
                separated = false;
                impacted = resolveContact(state, contact, config) || impacted;
            }
        }
        if (separated) {
            break;
        }
    }
    return impacted;
}

// Backward Euler wheel rotation avoids an explicit tire spring becoming unstable
// at zero vehicle speed. Coulomb brakes can hold a wheel at exactly zero; the
// bisection is deterministic and allocation-free, including under full handbrake.
double wheelRotation(double previousOmega, double driveTorque, double brakeTorque,
                     double longitudinal, double lateral, double load, double friction,
                     double radius, double step) {
    constexpr double inertia = 2.1;
    const double inertiaRate = inertia / step;
    const auto tireTorque = [&](double omega) {
        return radius * evaluateTire(longitudinal, lateral, omega * radius, load,
                                      friction).longitudinalForce;
    };
    const double zeroResidual = -inertiaRate * previousOmega - driveTorque + tireTorque(0.0);
    if (std::abs(zeroResidual) <= brakeTorque) {
        return 0.0;
    }
    const double brakeSign = zeroResidual < 0.0 ? 1.0 : -1.0;
    const double forceBound = std::max(0.0, load) * friction * radius;
    // This interval contains every possible reaction force of the friction circle.
    const double center = previousOmega + (driveTorque - brakeSign * brakeTorque) / inertiaRate;
    double lower = std::max(-12000.0, center - forceBound / inertiaRate - 1.0);
    double upper = std::min(12000.0, center + forceBound / inertiaRate + 1.0);
    if (brakeSign > 0.0) {
        lower = std::max(0.0, lower);
    } else {
        upper = std::min(0.0, upper);
    }
    for (std::size_t iteration = 0; iteration < 30; ++iteration) {
        const double candidate = 0.5 * (lower + upper);
        const double residual = inertiaRate * (candidate - previousOmega)
            - driveTorque + brakeSign * brakeTorque + tireTorque(candidate);
        if (residual > 0.0) {
            upper = candidate;
        } else {
            lower = candidate;
        }
    }
    return 0.5 * (lower + upper);
}

void integrate(VehicleState& state, const DriverInput& requested,
               const VehicleConfig& config, double step) {
    const Vec2 heading = forward(state.yaw);
    const Vec2 lateralAxis = right(state.yaw);
    const double longitudinalSpeed = dot(state.velocity, heading);
    const double speed = length(state.velocity);
    double throttle = bounded(requested.throttle, 0.0, 1.0);
    double brake = bounded(requested.brake, 0.0, 1.0);
    if ((requested.reverse && longitudinalSpeed > 1.0)
        || (!requested.reverse && longitudinalSpeed < -1.0)) {
        brake = std::max(brake, throttle);
        throttle = 0.0;
    } else if (requested.reverse) {
        state.gear = -1;
    } else if (state.gear < 1) {
        state.gear = 1;
    }

    constexpr std::array<double, 5> ratios{3.483, 2.015, 1.391, 1.000, 0.719};
    if (state.gear > 0) {
        state.gear = std::clamp(state.gear, 1, 5);
        if (state.rpm > 7750.0 && state.gear < 5) {
            ++state.gear;
        } else if (state.rpm < 2800.0 && state.gear > 1) {
            --state.gear;
        }
    }
    const double ratio = state.gear < 0 ? 3.2 : ratios[static_cast<std::size_t>(state.gear - 1)];
    constexpr double finalDrive = 4.1;
    const double axleOmega = 0.5 * (std::abs(state.wheelOmega[2]) + std::abs(state.wheelOmega[3]));
    const double coupledRpm = axleOmega * ratio * finalDrive * 60.0 / twoPi;
    const double clutchRpm = 1050.0 + throttle * 1250.0 * std::exp(-speed * 0.6);
    const double rpmTarget = std::clamp(std::max(coupledRpm, clutchRpm), 1050.0, 9200.0);
    state.rpm += (rpmTarget - state.rpm) * (1.0 - std::exp(-step * 24.0));
    const double torqueCurve = 252.0 + 68.0 * std::exp(-std::pow((state.rpm - 5400.0) / 2700.0, 2.0));
    const double limiter = state.rpm > 8600.0 ? 0.12 : 1.0;
    const double driveTorque = throttle * torqueCurve * ratio * finalDrive * 0.87 * limiter
                             * (state.gear < 0 ? -1.0 : 1.0);
    const double steeringLimit = 0.78 / (1.0 + speed / 100.0);
    const double steeringTarget = bounded(requested.steer, -1.0, 1.0) * steeringLimit;
    state.steering = approach(state.steering, steeringTarget, 4.5 * step);

    state.loads = normalLoads(config, state.longitudinalAccel, state.lateralAccel);
    const double frontDistance = config.wheelbase * (1.0 - config.frontWeightFraction);
    const double rearDistance = config.wheelbase * config.frontWeightFraction;
    const std::array<Vec2, 4> wheelOffsets{{
        {-0.5 * config.track, frontDistance}, {0.5 * config.track, frontDistance},
        {-0.5 * config.track, -rearDistance}, {0.5 * config.track, -rearDistance}}};
    Vec2 force = state.velocity * -(12.0 + 0.44 * speed);
    double yawTorque = -state.yawRate * (90.0 + speed * 8.0);
    double squeal = 0.0;
    for (std::size_t wheel = 0; wheel < wheelOffsets.size(); ++wheel) {
        const bool front = wheel < 2;
        const Vec2 offset = lateralAxis * wheelOffsets[wheel].x + heading * wheelOffsets[wheel].z;
        const double tireYaw = state.yaw + (front ? state.steering : 0.0);
        const Vec2 tireForward = forward(tireYaw);
        const Vec2 tireRight = right(tireYaw);
        const Vec2 contactVelocity = pointVelocity(state.velocity, state.yawRate, offset);
        const double tireLongitudinal = dot(contactVelocity, tireForward);
        const double tireLateral = dot(contactVelocity, tireRight);
        const double tireDriveTorque = front ? 0.0 : 0.5 * driveTorque;
        // Front bias is deliberate; the handbrake acts only at the rear axle.
        double tireBrakeTorque = brake * (front ? 1250.0 : 850.0);
        if (!front && requested.handbrake) {
            tireBrakeTorque += 2800.0;
        }
        if (throttle < 0.02 && !front) {
            tireBrakeTorque += 24.0; // Closed-throttle engine braking.
        }
        state.wheelOmega[wheel] = wheelRotation(state.wheelOmega[wheel], tireDriveTorque,
            tireBrakeTorque, tireLongitudinal, tireLateral, state.loads[wheel],
            config.friction, config.wheelRadius, step);
        state.tires[wheel] = evaluateTire(tireLongitudinal, tireLateral,
            state.wheelOmega[wheel] * config.wheelRadius, state.loads[wheel], config.friction);
        const TireSample& tire = state.tires[wheel];
        const Vec2 tireForce = tireForward * tire.longitudinalForce + tireRight * tire.lateralForce;
        force += tireForce;
        yawTorque += yawCross(offset, tireForce);
        state.wheelAngle[wheel] = wrapAngle(state.wheelAngle[wheel] + state.wheelOmega[wheel] * step);
        const double slipEnergy = std::hypot(state.wheelOmega[wheel] * config.wheelRadius
                                              - tireLongitudinal, tireLateral);
        squeal = std::max(squeal, std::clamp((slipEnergy - 0.6) / 8.0, 0.0, 1.0)
                                     * std::clamp(tire.utilization, 0.0, 1.0));
    }
    const Vec2 acceleration = force / config.mass;
    state.velocity += acceleration * step;
    state.yawRate = std::clamp(state.yawRate + yawTorque / config.yawInertia * step, -8.0, 8.0);
    state.position += state.velocity * step;
    state.yaw = wrapAngle(state.yaw + state.yawRate * step);
    const double suspensionBlend = 1.0 - std::exp(-step * 15.0);
    state.longitudinalAccel += (dot(acceleration, heading) - state.longitudinalAccel) * suspensionBlend;
    state.lateralAccel += (dot(acceleration, lateralAxis) - state.lateralAccel) * suspensionBlend;
    state.loads = normalLoads(config, state.longitudinalAccel, state.lateralAccel);
    state.pitch += (-0.007 * state.longitudinalAccel - state.pitch) * (1.0 - std::exp(-step * 9.0));
    state.roll += (0.011 * state.lateralAccel - state.roll) * (1.0 - std::exp(-step * 8.0));
    state.pitch = std::clamp(state.pitch, -0.11, 0.11);
    state.roll = std::clamp(state.roll, -0.16, 0.16);
    state.tireSqueal += (squeal - state.tireSqueal) * (1.0 - std::exp(-step * 15.0));
    const double finalForward = dot(state.velocity, forward(state.yaw));
    state.driftAngle = std::atan2(dot(state.velocity, right(state.yaw)),
                                  std::sqrt(finalForward * finalForward + 0.75 * 0.75));
    if (length(state.velocity) < 0.012 && std::abs(state.yawRate) < 0.01 && throttle == 0.0) {
        state.velocity = {};
        state.yawRate = 0.0;
        state.wheelOmega.fill(0.0);
    }
}
} // namespace

double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.z * b.z; }
double length(Vec2 value) { return std::hypot(value.x, value.z); }
Vec2 forward(double yaw) { return {std::sin(yaw), std::cos(yaw)}; }
Vec2 right(double yaw) { return {std::cos(yaw), -std::sin(yaw)}; }
double wrapAngle(double angle) { return std::remainder(finiteOr(angle), twoPi); }

WheelLoads normalLoads(const VehicleConfig& config, double longitudinalAccel, double lateralAccel) {
    const double mass = std::clamp(finiteOr(config.mass, 1270.0), 1.0, 1000000.0);
    const double gravity = std::clamp(finiteOr(config.gravity, 9.81), 0.0, 100.0);
    const double normal = mass * gravity;
    const double height = std::clamp(finiteOr(config.cgHeight, 0.46), 0.0, 10.0);
    const double wheelbase = std::max(0.01, finiteOr(config.wheelbase, 2.425));
    const double track = std::max(0.01, finiteOr(config.track, 1.46));
    const double fraction = bounded(config.frontWeightFraction, 0.0, 1.0);
    const double longitudinalTransfer = mass * bounded(longitudinalAccel, -10000.0, 10000.0) * height / wheelbase;
    const double frontLoad = std::clamp(normal * fraction - longitudinalTransfer, 0.0, normal);
    const double rearLoad = normal - frontLoad;
    const double lateralTransfer = mass * bounded(lateralAccel, -10000.0, 10000.0) * height / track;
    // Load-proportional roll stiffness keeps an unloaded axle unloaded and
    // conserves each axle total even when one side reaches zero normal force.
    const double frontTransfer = std::clamp(lateralTransfer * (normal > 0.0 ? frontLoad / normal : 0.0),
                                            -0.5 * frontLoad, 0.5 * frontLoad);
    const double rearTransfer = std::clamp(lateralTransfer * (normal > 0.0 ? rearLoad / normal : 0.0),
                                           -0.5 * rearLoad, 0.5 * rearLoad);
    return {0.5 * frontLoad + frontTransfer, 0.5 * frontLoad - frontTransfer,
            0.5 * rearLoad + rearTransfer, 0.5 * rearLoad - rearTransfer};
}

TireSample evaluateTire(double longitudinalVelocity, double lateralVelocity,
                        double wheelSurfaceSpeed, double normalLoad, double friction) {
    const double longitudinal = bounded(longitudinalVelocity, -10000.0, 10000.0);
    const double lateral = bounded(lateralVelocity, -10000.0, 10000.0);
    const double surface = bounded(wheelSurfaceSpeed, -10000.0, 10000.0);
    const double denominator = std::hypot(longitudinal, 0.75);
    TireSample result{};
    result.slipRatio = std::clamp((surface - longitudinal) / denominator, -8.0, 8.0);
    result.slipAngle = std::atan2(lateral, denominator);
    const double slipX = result.slipRatio / 0.12;
    const double slipY = (lateral / denominator) / 0.16;
    const double combined = std::hypot(slipX, slipY);
    if (combined < 1.0e-12) {
        return result;
    }
    // Peaks near 0.126 slip ratio / 9.5 degrees, then smoothly falls toward
    // 76% of peak grip. The combined circle shares grip between drive and turn.
    result.utilization = std::sin(1.45 * std::atan(1.8 * combined));
    const double limit = std::clamp(finiteOr(normalLoad), 0.0, 100000000.0)
                       * std::clamp(finiteOr(friction), 0.0, 4.0);
    const double force = limit * result.utilization;
    result.longitudinalForce = force * slipX / combined;
    result.lateralForce = -force * slipY / combined;
    return result;
}

Garage makeGarage() {
    Garage garage{};
    for (const double z : {-28.0, 0.0, 28.0}) {
        for (const double x : {-28.0, -14.0, 14.0, 28.0}) {
            garage.pillars.push_back({{x, z}, {0.7, 0.7}});
        }
    }
    return garage;
}

Contact pillarContact(Vec2 position, double yaw, const VehicleConfig& config, const Pillar& pillar) {
    Contact result{};
    double minimum = std::numeric_limits<double>::max();
    const Vec2 centerOffset = position - pillar.center;
    const std::array<Vec2, 4> axes{right(yaw), forward(yaw), Vec2{1.0, 0.0}, Vec2{0.0, 1.0}};
    for (const Vec2 axis : axes) {
        const double carRadius = projectionRadius(axis, yaw, config);
        const double pillarRadius = std::abs(axis.x) * pillar.halfExtent.x
                                  + std::abs(axis.z) * pillar.halfExtent.z;
        const double distance = dot(centerOffset, axis);
        const double overlap = carRadius + pillarRadius - std::abs(distance);
        if (overlap <= 1.0e-9) {
            return {};
        }
        if (overlap < minimum) {
            minimum = overlap;
            result.normal = axis * (distance >= 0.0 ? 1.0 : -1.0);
        }
    }
    result.hit = true;
    result.penetration = minimum;
    result.point = supportPoint(position, yaw, config, result.normal * -1.0);
    return result;
}

std::vector<Contact> wallContacts(Vec2 position, double yaw, const VehicleConfig& config,
                                  const Garage& garage) {
    std::vector<Contact> result;
    result.reserve(4);
    const double radiusX = projectionRadius({1.0, 0.0}, yaw, config);
    const double radiusZ = projectionRadius({0.0, 1.0}, yaw, config);
    const auto append = [&](double penetration, Vec2 normal) {
        if (penetration > 1.0e-9) {
            result.push_back({true, normal, penetration,
                              supportPoint(position, yaw, config, normal * -1.0)});
        }
    };
    append(position.x + radiusX - garage.halfWidth, {-1.0, 0.0});
    append(-position.x + radiusX - garage.halfWidth, {1.0, 0.0});
    append(position.z + radiusZ - garage.halfDepth, {0.0, -1.0});
    append(-position.z + radiusZ - garage.halfDepth, {0.0, 1.0});
    return result;
}

Vec2 clipCameraBoom(Vec2 anchor, Vec2 desired, const Garage& garage, double clearance) {
    const double margin = std::clamp(finiteOr(clearance, 0.3), 0.0, 100.0);
    const double limitX = std::max(0.0, finiteOr(garage.halfWidth, 42.0) - margin);
    const double limitZ = std::max(0.0, finiteOr(garage.halfDepth, 56.0) - margin);
    anchor = {std::clamp(finiteOr(anchor.x), -limitX, limitX),
              std::clamp(finiteOr(anchor.z), -limitZ, limitZ)};
    desired = {std::clamp(finiteOr(desired.x, anchor.x), -limitX, limitX),
               std::clamp(finiteOr(desired.z, anchor.z), -limitZ, limitZ)};
    const Vec2 direction = desired - anchor;
    const double distance = length(direction);
    if (distance <= 1.0e-10) {
        return anchor;
    }
    double fraction = 1.0;
    for (const Pillar& pillar : garage.pillars) {
        const Vec2 extent{std::max(0.0, pillar.halfExtent.x) + margin,
                          std::max(0.0, pillar.halfExtent.z) + margin};
        const Vec2 minimum = pillar.center - extent;
        const Vec2 maximum = pillar.center + extent;
        double entry = 0.0;
        double exit = 1.0;
        const auto slab = [&](double start, double delta, double low, double high) {
            if (std::abs(delta) < 1.0e-12) {
                return start >= low && start <= high;
            }
            const double first = (low - start) / delta;
            const double second = (high - start) / delta;
            entry = std::max(entry, std::min(first, second));
            exit = std::min(exit, std::max(first, second));
            return entry <= exit;
        };
        if (slab(anchor.x, direction.x, minimum.x, maximum.x)
            && slab(anchor.z, direction.z, minimum.z, maximum.z)
            && exit > 1.0e-10 && entry <= fraction) {
            fraction = std::max(0.0, entry - 1.0e-4 / distance);
        }
    }
    return anchor + direction * fraction;
}

VehicleState resetVehicle(const VehicleConfig& config) {
    VehicleState state{};
    state.loads = normalLoads(config, 0.0, 0.0);
    return state;
}

void stepVehicle(VehicleState& state, const DriverInput& input,
                 const Garage& garage, const VehicleConfig& config, double dt) {
    if (!isFinite(state)) {
        state = resetVehicle(config);
    }
    if (!std::isfinite(dt) || dt <= 0.0) {
        return;
    }
    const double duration = std::min(dt, 0.1);
    // Translation plus rotational corner travel bounds every microstep to 20 cm.
    // Even a thin pillar cannot cross the car's complete footprint in one step.
    const double sweepSpeed = length(state.velocity)
        + std::abs(state.yawRate) * std::hypot(config.halfWidth, config.halfLength) + 2.0;
    const double subdivisions = std::max(duration * 480.0, sweepSpeed * duration / 0.20);
    const auto count = static_cast<std::size_t>(std::clamp(std::ceil(subdivisions), 1.0, 16384.0));
    const double step = duration / static_cast<double>(count);
    bool impacted = resolveGarage(state, garage, config);
    for (std::size_t substep = 0; substep < count; ++substep) {
        integrate(state, input, config, step);
        impacted = resolveGarage(state, garage, config) || impacted;
    }
    if (impacted) {
        ++state.collisionCount;
    }
    if (!isFinite(state)) {
        state = resetVehicle(config);
    }
}

bool isFinite(const VehicleState& state) {
    const std::array<double, 15> scalars{state.position.x, state.position.z,
        state.velocity.x, state.velocity.z, state.yaw, state.yawRate, state.steering,
        state.longitudinalAccel, state.lateralAccel, state.pitch, state.roll,
        state.rpm, state.driftAngle, state.tireSqueal, static_cast<double>(state.gear)};
    for (const double value : scalars) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    for (std::size_t wheel = 0; wheel < state.loads.size(); ++wheel) {
        const TireSample& tire = state.tires[wheel];
        if (!std::isfinite(state.loads[wheel]) || !std::isfinite(state.wheelOmega[wheel])
            || !std::isfinite(state.wheelAngle[wheel]) || !std::isfinite(tire.slipRatio)
            || !std::isfinite(tire.slipAngle) || !std::isfinite(tire.longitudinalForce)
            || !std::isfinite(tire.lateralForce) || !std::isfinite(tire.utilization)) {
            return false;
        }
    }
    return true;
}

void Simulation::reset() {
    current = resetVehicle(config);
    previous = current;
    accumulator = 0.0;
    ticks = 0;
}

std::size_t Simulation::advance(double frameSeconds, const DriverInput& input,
                                StepObserver observer, void* context) {
    accumulator += std::clamp(finiteOr(frameSeconds), 0.0, maxFrameDelta);
    std::size_t steps = 0;
    while (accumulator + 1.0e-12 >= fixedStep && steps < maxStepsPerFrame) {
        previous = current;
        stepVehicle(current, input, garage, config, fixedStep);
        accumulator = std::max(0.0, accumulator - fixedStep);
        ++ticks;
        ++steps;
        if (observer != nullptr) {
            observer(current, fixedStep, context);
        }
    }
    if (accumulator >= fixedStep) {
        accumulator = std::fmod(accumulator, fixedStep);
    }
    return steps;
}

double Simulation::alpha() const {
    return std::clamp(accumulator / fixedStep, 0.0, 1.0);
}

VehicleState Simulation::interpolated() const {
    const double blend = alpha();
    const auto interpolate = [blend](double first, double second) {
        return first + (second - first) * blend;
    };
    VehicleState result = current;
    result.position = previous.position + (current.position - previous.position) * blend;
    result.velocity = previous.velocity + (current.velocity - previous.velocity) * blend;
    result.yaw = wrapAngle(previous.yaw + wrapAngle(current.yaw - previous.yaw) * blend);
    result.yawRate = interpolate(previous.yawRate, current.yawRate);
    result.steering = interpolate(previous.steering, current.steering);
    result.pitch = interpolate(previous.pitch, current.pitch);
    result.roll = interpolate(previous.roll, current.roll);
    result.rpm = interpolate(previous.rpm, current.rpm);
    for (std::size_t wheel = 0; wheel < result.wheelAngle.size(); ++wheel) {
        result.wheelAngle[wheel] = wrapAngle(previous.wheelAngle[wheel]
            + wrapAngle(current.wheelAngle[wheel] - previous.wheelAngle[wheel]) * blend);
    }
    return result;
}
} // namespace drift
