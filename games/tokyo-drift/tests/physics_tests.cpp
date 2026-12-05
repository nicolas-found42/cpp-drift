#include <drift/physics.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>

#if __cplusplus <= 202302L
#error These tests must be compiled in C++26 mode.
#endif

namespace {
using drift::DriverInput;
using drift::Garage;
using drift::Simulation;
using drift::Vec2;
using drift::VehicleConfig;
using drift::VehicleState;
constexpr double pi = std::numbers::pi_v<double>;

void require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void near(double actual, double expected, double tolerance, std::string_view message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string(message) + ": actual="
            + std::to_string(actual) + ", expected=" + std::to_string(expected)
            + ", tolerance=" + std::to_string(tolerance));
    }
}

Garage openSpace() {
    Garage garage;
    garage.halfWidth = 10000.0;
    garage.halfDepth = 10000.0;
    return garage;
}

VehicleState rollingState(Vec2 position, Vec2 velocity, double yaw = 0.0) {
    const VehicleConfig config;
    auto state = drift::resetVehicle(config);
    state.position = position;
    state.velocity = velocity;
    state.yaw = yaw;
    state.wheelOmega.fill(drift::dot(velocity, drift::forward(yaw)) / config.wheelRadius);
    return state;
}

void advanceSteps(VehicleState& state, DriverInput input, std::size_t count,
                  const Garage& garage = openSpace()) {
    const VehicleConfig config;
    for (std::size_t step = 0; step < count; ++step) {
        drift::stepVehicle(state, input, garage, config, Simulation::fixedStep);
        require(drift::isFinite(state), "Simulation produced a non-finite state");
    }
}

double totalLoad(const drift::WheelLoads& loads) {
    return std::accumulate(loads.begin(), loads.end(), 0.0);
}

void loadsStatic() {
    const VehicleConfig config;
    const auto loads = drift::normalLoads(config, 0.0, 0.0);
    const double weight = config.mass * config.gravity;
    near(totalLoad(loads), weight, 1.0e-9, "Static weight must equal m*g");
    near(loads[0], weight * config.frontWeightFraction * 0.5, 1.0e-9,
         "Front static corner weight");
    near(loads[2], weight * (1.0 - config.frontWeightFraction) * 0.5, 1.0e-9,
         "Rear static corner weight");
    near(loads[0], loads[1], 1.0e-9, "Front left/right static symmetry");
    near(loads[2], loads[3], 1.0e-9, "Rear left/right static symmetry");
}

void loadsLongitudinal() {
    const VehicleConfig config;
    const auto rest = drift::normalLoads(config, 0.0, 0.0);
    for (const double acceleration : {-7.0, -2.0, 2.0, 6.0}) {
        const auto loads = drift::normalLoads(config, acceleration, 0.0);
        const double transfer = config.mass * acceleration * config.cgHeight / config.wheelbase;
        near(loads[0] + loads[1], rest[0] + rest[1] - transfer, 1.0e-8,
             "Longitudinal axle transfer must follow m*a*h/wheelbase");
        near(loads[2] + loads[3], rest[2] + rest[3] + transfer, 1.0e-8,
             "Rear load must gain precisely the front load loss");
        near(totalLoad(loads), config.mass * config.gravity, 1.0e-8,
             "Acceleration/braking must conserve normal load");
        require((acceleration > 0.0) == (loads[0] < rest[0]),
                "Acceleration unloads front; braking loads front");
    }
}

void loadsLateral() {
    const VehicleConfig config;
    const double weight = config.mass * config.gravity;
    for (const double acceleration : {-7.0, -2.0, 2.0, 7.0}) {
        const auto loads = drift::normalLoads(config, 0.0, acceleration);
        const double transfer = config.mass * acceleration * config.cgHeight / config.track;
        near(loads[0] + loads[2], weight * 0.5 + transfer, 1.0e-8,
             "Cornering transfers load to the outside pair");
        near(loads[1] + loads[3], weight * 0.5 - transfer, 1.0e-8,
             "Inside pair loses the same load");
        const auto opposite = drift::normalLoads(config, 0.0, -acceleration);
        near(loads[0], opposite[1], 1.0e-8, "Mirrored front cornering response");
        near(loads[2], opposite[3], 1.0e-8, "Mirrored rear cornering response");
    }
}

void loadsExtreme() {
    const VehicleConfig config;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::array<double, 11> accelerations{-1.0e30, -1000.0, -20.0, -2.0,
        0.0, 2.0, 20.0, 1000.0, 1.0e30, nan, inf};
    for (const double longitudinal : accelerations) {
        for (const double lateral : accelerations) {
            const auto loads = drift::normalLoads(config, longitudinal, lateral);
            for (const double load : loads) {
                require(std::isfinite(load) && load >= 0.0,
                        "Clamping must never produce negative/NaN wheel loads");
            }
            near(totalLoad(loads), config.mass * config.gravity, 1.0e-7,
                 "Extreme load transfer must preserve total normal load");
        }
    }
    const auto airborneSide = drift::normalLoads(config, 0.0, 1000.0);
    near(airborneSide[1] + airborneSide[3], 0.0, 1.0e-9,
         "Inside wheels clamp to zero under extreme lateral acceleration");
}

void tireSlip() {
    const auto rolling = drift::evaluateTire(12.0, 0.0, 12.0, 3000.0);
    near(rolling.slipRatio, 0.0, 1.0e-12, "Pure rolling has zero longitudinal slip");
    near(rolling.longitudinalForce, 0.0, 1.0e-12, "Pure rolling has no drive force");
    const auto drive = drift::evaluateTire(12.0, 2.0, 14.0, 3000.0);
    const auto brake = drift::evaluateTire(12.0, -2.0, 10.0, 3000.0);
    require(drive.slipRatio > 0.0 && drive.longitudinalForce > 0.0,
            "Faster surface speed gives positive slip and drive force");
    require(brake.slipRatio < 0.0 && brake.longitudinalForce < 0.0,
            "Slower surface speed produces braking force");
    require(drive.slipAngle > 0.0 && drive.lateralForce < 0.0,
            "Positive lateral slip must be opposed by tire force");
    require(brake.slipAngle < 0.0 && brake.lateralForce > 0.0,
            "Negative lateral slip must be opposed by tire force");
    const auto reverse = drift::evaluateTire(-12.0, 2.0, -14.0, 3000.0);
    require(reverse.slipRatio < 0.0 && reverse.longitudinalForce < 0.0,
            "Reverse wheelspin accelerates in reverse");
    near(drive.slipRatio, 2.0 / std::hypot(12.0, 0.75), 1.0e-12,
         "Regularized longitudinal slip calculation");
    near(drive.slipAngle, std::atan2(2.0, std::hypot(12.0, 0.75)), 1.0e-12,
         "Regularized lateral slip angle calculation");
}

void tireZero() {
    const auto tire = drift::evaluateTire(0.0, 0.0, 0.0, 3000.0);
    near(tire.slipRatio, 0.0, 0.0, "Stationary slip ratio");
    near(tire.slipAngle, 0.0, 0.0, "Stationary slip angle");
    near(tire.longitudinalForce, 0.0, 0.0, "Stationary longitudinal force");
    near(tire.lateralForce, 0.0, 0.0, "Stationary lateral force");
    auto state = drift::resetVehicle();
    const Vec2 initial = state.position;
    advanceSteps(state, {}, 1200);
    near(drift::length(state.position - initial), 0.0, 1.0e-10,
         "An untouched car must not creep or accumulate jitter");
    near(drift::length(state.velocity), 0.0, 1.0e-10, "Rest velocity remains zero");
    near(state.yawRate, 0.0, 1.0e-10, "Rest yaw remains stable");
}

void tireLowSpeed() {
    for (const double speed : {-0.1, -0.01, -1.0e-7, 0.0, 1.0e-7, 0.01, 0.1}) {
        const auto tire = drift::evaluateTire(speed, speed * 0.2, speed * 1.1, 3000.0);
        require(std::isfinite(tire.slipRatio) && std::isfinite(tire.slipAngle),
                "Low-speed slips must remain finite through zero");
        require(std::isfinite(tire.longitudinalForce) && std::isfinite(tire.lateralForce),
                "Low-speed forces must remain finite through zero");
        require(std::abs(tire.slipRatio) < 0.02 && std::abs(tire.slipAngle) < 0.03,
                "Tiny speeds must not cause singular slip spikes");
    }
    const auto left = drift::evaluateTire(-1.0e-7, 1.0e-7, 0.0, 3000.0);
    const auto right = drift::evaluateTire(1.0e-7, 1.0e-7, 0.0, 3000.0);
    require(std::abs(left.longitudinalForce - right.longitudinalForce) < 0.03,
            "Force must be continuous across zero longitudinal velocity");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto invalid = drift::evaluateTire(nan, nan, nan, nan);
    require(std::isfinite(invalid.longitudinalForce) && std::isfinite(invalid.lateralForce),
            "Invalid tire input must not propagate NaNs");
    const auto unloaded = drift::evaluateTire(20.0, 10.0, 30.0, -100.0);
    near(std::hypot(unloaded.longitudinalForce, unloaded.lateralForce), 0.0, 0.0,
         "An unloaded wheel generates no tire force");
}

void tireSaturation() {
    constexpr double load = 3000.0;
    constexpr double friction = 1.08;
    constexpr double limit = load * friction;
    double peakForce = 0.0;
    for (std::size_t index = 0; index <= 500; ++index) {
        const double slipSpeed = static_cast<double>(index) * 0.1;
        const auto tire = drift::evaluateTire(20.0, 0.0, 20.0 + slipSpeed, load, friction);
        peakForce = std::max(peakForce, tire.longitudinalForce);
        require(tire.longitudinalForce <= limit + 1.0e-8,
                "Longitudinal grip must not exceed mu*normalLoad");
        const auto combined = drift::evaluateTire(20.0, slipSpeed, 20.0 + slipSpeed, load, friction);
        require(std::hypot(combined.longitudinalForce, combined.lateralForce) <= limit + 1.0e-8,
                "Combined braking/driving and cornering share one friction circle");
    }
    const auto slide = drift::evaluateTire(20.0, 0.0, 60.0, load, friction);
    require(peakForce > limit * 0.99, "Tire curve must reach peak grip");
    require(slide.longitudinalForce < peakForce * 0.92,
            "Excess slip must pass the peak into a distinct sliding regime");
    require(slide.longitudinalForce > peakForce * 0.65,
            "Sliding grip must remain sufficient for controllable recovery");
    const auto cornerOnly = drift::evaluateTire(20.0, 2.0, 20.0, load, friction);
    const auto poweredCorner = drift::evaluateTire(20.0, 2.0, 30.0, load, friction);
    require(std::abs(poweredCorner.lateralForce) < std::abs(cornerOnly.lateralForce),
            "Rear wheelspin must reduce available lateral grip");
}

void pillarDetection() {
    const VehicleConfig config;
    const drift::Pillar pillar{{2.4, 0.0}, {0.7, 0.7}};
    require(!drift::pillarContact({}, 0.0, config, pillar).hit,
            "Narrow side of forward-facing car must clear pillar");
    require(drift::pillarContact({}, pi * 0.5, config, pillar).hit,
            "Rotating car length toward pillar must detect collision");
    const drift::Pillar falseAabbPositive{{2.6, 2.6}, {0.7, 0.7}};
    require(!drift::pillarContact({}, pi * 0.25, config, falseAabbPositive).hit,
            "SAT must reject separated diagonal corners despite AABB overlap");
    require(!drift::pillarContact({20.0, 30.0}, 0.37, config, pillar).hit,
            "Distant geometry must not collide");
}

void pillarMtv() {
    const VehicleConfig config;
    const std::array<drift::Pillar, 2> pillars{{{{0.0, 0.0}, {0.7, 0.7}},
                                               {{0.0, 0.0}, {5.0, 5.0}}}};
    for (const auto& pillar : pillars) {
        for (const double yaw : {0.0, 0.23, pi * 0.25, pi * 0.5, -0.63}) {
            const Vec2 position{0.25, -0.15};
            const auto contact = drift::pillarContact(position, yaw, config, pillar);
            require(contact.hit && contact.penetration > 0.0,
                    "Overlapping and contained cars need a nonzero MTV");
            near(drift::length(contact.normal), 1.0, 1.0e-12, "MTV normal must be unit length");
            const Vec2 separated = position + contact.normal * (contact.penetration + 1.0e-7);
            require(!drift::pillarContact(separated, yaw, config, pillar).hit,
                    "Applying the MTV must fully separate including containment");
            const Vec2 insufficient = position + contact.normal * (contact.penetration * 0.999);
            require(drift::pillarContact(insufficient, yaw, config, pillar).hit,
                    "A shorter translation must still overlap on the selected axis");
        }
    }
}

void wallContacts() {
    const VehicleConfig config;
    const Garage garage;
    require(drift::wallContacts({}, 0.8, config, garage).empty(), "Car in center clears perimeter");
    const Vec2 corner{garage.halfWidth - 0.2, garage.halfDepth - 0.2};
    for (const double yaw : {0.0, 0.43, pi * 0.5}) {
        const auto contacts = drift::wallContacts(corner, yaw, config, garage);
        require(contacts.size() == 2, "A perimeter corner needs two simultaneous contacts");
        Vec2 separated = corner;
        for (const auto& contact : contacts) {
            require(contact.normal.x <= 0.0 && contact.normal.z <= 0.0,
                    "Positive perimeter wall normals point inward");
            separated += contact.normal * (contact.penetration + 1.0e-7);
        }
        require(drift::wallContacts(separated, yaw, config, garage).empty(),
                "Wall MTVs must leave all oriented corners inside the garage");
    }
    const auto nearSide = drift::wallContacts({garage.halfWidth - 1.5, 0.0}, 0.0, config, garage);
    const auto rotated = drift::wallContacts({garage.halfWidth - 1.5, 0.0}, pi * 0.5, config, garage);
    require(nearSide.empty() && !rotated.empty(), "Perimeter detection must use oriented extents");
}

void cameraClearance() {
    const Garage garage = drift::makeGarage();
    const Vec2 obstructed = drift::clipCameraBoom({14.0, 7.5}, {14.0, 0.0}, garage);
    near(obstructed.x, 14.0, 1.0e-12, "Straight camera boom keeps its lateral axis");
    require(obstructed.z > 1.0 && obstructed.z < 1.01,
            "Camera stops outside the pillar plus 0.3m clearance, not inside concrete");

    const Vec2 diagonal = drift::clipCameraBoom({12.0, 4.0}, {15.0, -2.0}, garage);
    require(diagonal.x > 13.49 && diagonal.x < 13.51
                && diagonal.z > 1.0 && diagonal.z < 1.01,
            "Diagonal boom uses the earliest slab entry and remains on its segment");
    const double separation = std::hypot(std::max(std::abs(diagonal.x - 14.0) - 0.7, 0.0),
                                         std::max(std::abs(diagonal.z) - 0.7, 0.0));
    require(separation >= 0.3, "Camera clearance is measured from the actual pillar boundary");

    const Vec2 clear = drift::clipCameraBoom({0.0, -10.0}, {0.0, -20.0}, garage);
    near(clear.x, 0.0, 0.0, "Unobstructed camera endpoint X is unchanged");
    near(clear.z, -20.0, 0.0, "Unobstructed camera endpoint Z is unchanged");
    const Vec2 stationary = drift::clipCameraBoom({0.0, -10.0}, {0.0, -10.0}, garage);
    near(stationary.z, -10.0, 0.0, "Zero-length boom has no division-by-zero displacement");

    Garage walls;
    walls.halfWidth = 10.0;
    walls.halfDepth = 20.0;
    const Vec2 outside = drift::clipCameraBoom({0.0, 0.0}, {100.0, -100.0}, walls);
    near(outside.x, 9.7, 1.0e-12, "Camera remains inside the right perimeter with clearance");
    near(outside.z, -19.7, 1.0e-12, "Camera remains inside the south perimeter with clearance");

    Garage nearest = openSpace();
    nearest.pillars = {{{0.0, -6.0}, {0.7, 0.7}}, {{0.0, -2.0}, {0.7, 0.7}}};
    const Vec2 firstHit = drift::clipCameraBoom({0.0, 3.0}, {0.0, -10.0}, nearest);
    require(firstHit.z > -1.0 && firstHit.z < -0.99,
            "The nearest obstruction wins even when listed after the farther pillar");
}

void collisionPillarFast() {
    Garage garage = openSpace();
    garage.pillars.push_back({{0.0, 0.0}, {0.12, 0.12}});
    const VehicleConfig config;
    auto state = rollingState({0.0, -15.0}, {0.0, 250.0});
    drift::stepVehicle(state, {}, garage, config, 0.1);
    require(drift::isFinite(state), "High-speed pillar impact must remain finite");
    require(state.collisionCount > 0, "A 250 m/s sweep must hit a thin pillar");
    require(state.position.z < 0.0, "Car must not tunnel to the far side of a pillar");
    require(!drift::pillarContact(state.position, state.yaw, config, garage.pillars[0]).hit,
            "High-speed pillar collision must finish separated");
    require(state.velocity.z < 10.0, "Normal collision impulse must arrest incoming speed");
}

void collisionWallFast() {
    Garage garage;
    garage.halfWidth = 20.0;
    garage.halfDepth = 40.0;
    const VehicleConfig config;
    auto state = rollingState({0.0, 0.0}, {300.0, 0.0}, pi * 0.5);
    drift::stepVehicle(state, {}, garage, config, 0.1);
    require(drift::isFinite(state), "High-speed wall collision must remain finite");
    require(state.collisionCount > 0, "High-speed wall sweep must register impact");
    require(drift::wallContacts(state.position, state.yaw, config, garage).empty(),
            "High-speed car must remain fully inside oriented perimeter");
    require(state.velocity.x < 10.0, "Wall impulse must arrest incoming normal speed");
}

void collisionDeflection() {
    Garage garage;
    garage.halfWidth = 20.0;
    garage.halfDepth = 80.0;
    const VehicleConfig config;
    auto state = rollingState({16.0, 0.0}, {80.0, 50.0}, 0.7);
    const double energyBefore = 0.5 * config.mass * drift::dot(state.velocity, state.velocity);
    drift::stepVehicle(state, {}, garage, config, 0.1);
    require(state.collisionCount > 0, "Oblique impact should make wall contact");
    require(state.velocity.z > 5.0, "Impact should retain tangential motion for a wall slide");
    require(state.velocity.x < 40.0, "Impact must strongly reduce normal motion");
    require(std::abs(state.yawRate) > 0.01, "Off-center impact must deflect angular motion");
    const double energyAfter = 0.5 * config.mass * drift::dot(state.velocity, state.velocity)
        + 0.5 * config.yawInertia * state.yawRate * state.yawRate;
    require(energyAfter <= energyBefore * 1.01, "Passive collision response must not create energy");
    require(drift::wallContacts(state.position, state.yaw, config, garage).empty(),
            "Oblique impact must finish separated from the wall");
}

void accelerationBraking() {
    auto state = drift::resetVehicle();
    DriverInput throttle;
    throttle.throttle = 1.0;
    advanceSteps(state, throttle, 360);
    const double acceleratedSpeed = drift::length(state.velocity);
    require(acceleratedSpeed > 7.0, "Throttle must accelerate the car to useful driving speed");
    require(state.position.z > -28.0, "Acceleration must move the car forward");
    require(state.loads[2] + state.loads[3] > 1270.0 * 9.81 * 0.49,
            "Driving acceleration must produce rearward load transfer in the integrated state");
    require(state.pitch < -0.005, "Acceleration must pitch the +Z nose upward");
    DriverInput brake;
    brake.brake = 1.0;
    advanceSteps(state, brake, 30);
    require(state.loads[0] + state.loads[1] > 1270.0 * 9.81 * 0.51,
            "Braking must produce forward load transfer in the integrated state");
    require(state.pitch > 0.005, "Braking must pitch the +Z nose downward");
    advanceSteps(state, brake, 450);
    require(drift::length(state.velocity) < 0.25, "Full braking must bring the car to a stable stop");
    require(drift::length(state.velocity) < acceleratedSpeed * 0.05,
            "Braking must remove most translational speed");
    for (const double steering : {-0.2, 0.2}) {
        auto corner = drift::resetVehicle();
        advanceSteps(corner, DriverInput{0.5, 0.0, 0.0, false, false}, 360);
        advanceSteps(corner, DriverInput{0.25, 0.0, steering, false, false}, 120);
        require(corner.lateralAccel * steering > 0.5,
                "Steering must generate acceleration toward the requested side");
        const double leftLoad = corner.loads[0] + corner.loads[2];
        const double rightLoad = corner.loads[1] + corner.loads[3];
        require((leftLoad - rightLoad) * steering > 100.0,
                "Cornering must load the outside pair of wheels");
        require(corner.roll * steering > 0.002,
                "Body roll must lower the loaded outside side under the +Z rotation convention");
    }
}

void driftRecovery() {
    auto state = drift::resetVehicle();
    // Reach the turn through actual driving so wheel speeds, drivetrain and
    // suspension are in a physically consistent state at drift initiation.
    advanceSteps(state, DriverInput{0.85, 0.0, 0.0, false, false}, 360);
    for (std::size_t tick = 0; tick < 120; ++tick) {
        const bool handbrake = tick >= 72 && tick < 108;
        advanceSteps(state, DriverInput{0.35, 0.0, 0.65, handbrake, false}, 1);
    }
    require(std::abs(state.driftAngle) > 0.12, "Steering plus rear handbrake must initiate sideslip");
    require(std::abs(state.yawRate) > 0.2, "Drift initiation must rotate the chassis");
    const double initialAngle = std::abs(state.driftAngle);
    const double initialYawRate = std::abs(state.yawRate);
    auto continuedTurn = state;
    double peakSlide = initialAngle;
    for (std::size_t step = 0; step < 180; ++step) {
        DriverInput recover;
        recover.throttle = 0.35;
        recover.steer = std::clamp(2.0 * state.driftAngle, -1.0, 1.0);
        drift::stepVehicle(state, recover, openSpace(), VehicleConfig{}, Simulation::fixedStep);
        drift::stepVehicle(continuedTurn, DriverInput{0.35, 0.0, 0.65, false, false},
                           openSpace(), VehicleConfig{}, Simulation::fixedStep);
        require(drift::isFinite(state), "Counter-steer recovery must remain finite");
        peakSlide = std::max(peakSlide, std::abs(state.driftAngle));
    }
    require(peakSlide < 0.85, "A recoverable slide should not become an uncontrollable spin");
    require(std::abs(state.driftAngle) < initialAngle * 0.5,
            "Releasing handbrake and counter-steering must reduce sideslip");
    require(std::abs(state.yawRate) < initialYawRate * 0.5,
            "Counter-steer recovery must reduce yaw rotation");
    require(drift::length(state.velocity) > 8.0,
            "Recovery must occur while still moving, not solely by stopping");
    require(std::abs(continuedTurn.driftAngle) > 0.5,
            "The same slide with continued turn-in should remain unstable");
    require(std::abs(state.driftAngle) < std::abs(continuedTurn.driftAngle) * 0.2,
            "Counter-steering must recover much better than continued turn-in");
}

void resetInvariants() {
    Simulation simulation;
    simulation.advance(0.035, DriverInput{1.0, 0.0, 0.7, true, false});
    simulation.current.position = {40.0, 55.0};
    simulation.current.velocity = {20.0, 30.0};
    simulation.current.yawRate = 3.0;
    simulation.current.collisionCount = 12;
    simulation.current.gear = -1;
    simulation.current.tireSqueal = 1.0;
    simulation.reset();
    const auto& state = simulation.current;
    require(drift::isFinite(state), "Reset state must be finite");
    near(state.position.x, 0.0, 0.0, "Reset spawn X");
    near(state.position.z, -38.0, 0.0, "Reset spawn Z");
    near(drift::length(state.velocity), 0.0, 0.0, "Reset clears all linear motion");
    near(state.yawRate, 0.0, 0.0, "Reset clears angular motion");
    near(state.yaw, 0.0, 0.0, "Reset heading");
    near(state.steering, 0.0, 0.0, "Reset steering");
    near(state.pitch, 0.0, 0.0, "Reset pitch");
    near(state.roll, 0.0, 0.0, "Reset roll");
    near(state.tireSqueal, 0.0, 0.0, "Reset tire squeal");
    near(simulation.accumulator, 0.0, 0.0, "Reset clears leftover frame time");
    require(state.gear == 1 && state.rpm == 1050.0, "Reset returns first gear and idle rpm");
    require(state.collisionCount == 0 && simulation.ticks == 0, "Reset clears collision/time counters");
    require(drift::wallContacts(state.position, state.yaw, simulation.config, simulation.garage).empty(),
            "Reset spawn must clear every wall");
    for (const auto& pillar : simulation.garage.pillars) {
        require(!drift::pillarContact(state.position, state.yaw, simulation.config, pillar).hit,
                "Reset spawn must clear every pillar");
    }
    for (std::size_t wheel = 0; wheel < 4; ++wheel) {
        near(state.wheelOmega[wheel], 0.0, 0.0, "Reset wheel rotation rate");
        near(state.wheelAngle[wheel], 0.0, 0.0, "Reset wheel angle");
        near(state.tires[wheel].slipRatio, 0.0, 0.0, "Reset tire slip");
    }
    near(drift::length(simulation.interpolated().position - state.position), 0.0, 0.0,
         "Reset previous/current transforms together to avoid camera streaks");
}

void compareState(const VehicleState& a, const VehicleState& b, double tolerance) {
    near(a.position.x, b.position.x, tolerance, "Deterministic position X");
    near(a.position.z, b.position.z, tolerance, "Deterministic position Z");
    near(a.velocity.x, b.velocity.x, tolerance, "Deterministic velocity X");
    near(a.velocity.z, b.velocity.z, tolerance, "Deterministic velocity Z");
    near(a.yaw, b.yaw, tolerance, "Deterministic yaw");
    near(a.yawRate, b.yawRate, tolerance, "Deterministic yaw rate");
    near(a.rpm, b.rpm, tolerance, "Deterministic engine RPM");
    near(a.pitch, b.pitch, tolerance, "Deterministic pitch");
    near(a.roll, b.roll, tolerance, "Deterministic roll");
    for (std::size_t wheel = 0; wheel < 4; ++wheel) {
        near(a.wheelOmega[wheel], b.wheelOmega[wheel], tolerance, "Deterministic wheel rotation");
        near(a.loads[wheel], b.loads[wheel], tolerance, "Deterministic wheel load");
    }
    require(a.collisionCount == b.collisionCount && a.gear == b.gear,
            "Deterministic collision and gearbox state");
}

void fixedCadence() {
    Simulation sixty;
    Simulation oneTwenty;
    struct Observations { std::uint64_t count{}; double distance{}; };
    Observations sixtyObserved;
    Observations oneTwentyObserved;
    const auto observe = [](const VehicleState& state, double dt, void* context) {
        require(context != nullptr, "Step callback context must be forwarded");
        auto& observations = *static_cast<Observations*>(context);
        near(dt, Simulation::fixedStep, 0.0, "Step observer receives fixed timestep");
        ++observations.count;
        observations.distance += drift::length(state.velocity) * dt;
    };
    sixty.garage = openSpace();
    oneTwenty.garage = openSpace();
    for (std::size_t frame = 0; frame < 600; ++frame) {
        DriverInput input;
        input.throttle = frame < 430 ? 0.8 : 0.15;
        input.steer = frame > 180 && frame < 270 ? 0.35 : -0.05;
        input.handbrake = frame >= 205 && frame < 215;
        require(sixty.advance(1.0 / 60.0, input, observe, &sixtyObserved) == 2,
                "60 Hz frame must integrate two physics ticks");
        require(oneTwenty.advance(1.0 / 120.0, input, observe, &oneTwentyObserved) == 1,
                "120 Hz frame must integrate one tick");
        oneTwenty.advance(1.0 / 120.0, input, observe, &oneTwentyObserved);
    }
    require(sixty.ticks == 1200 && oneTwenty.ticks == 1200, "Equal elapsed time must give equal ticks");
    compareState(sixty.current, oneTwenty.current, 0.0);
    near(sixty.accumulator, oneTwenty.accumulator, 1.0e-12, "Equal cadence accumulator remainder");
    require(sixtyObserved.count == 1200 && oneTwentyObserved.count == 1200,
            "Gameplay observers run once per physics tick at both display rates");
    near(sixtyObserved.distance, oneTwentyObserved.distance, 0.0,
         "Tick-based score/distance observations are display-rate independent");
    sixty.advance(Simulation::fixedStep * 0.25, {}, observe, &sixtyObserved);
    require(sixtyObserved.count == 1200, "A fractional frame must not trigger gameplay observers");
}

void interpolation() {
    Simulation simulation;
    simulation.previous.position = {2.0, 3.0};
    simulation.current.position = {6.0, 11.0};
    simulation.previous.yaw = pi - 0.1;
    simulation.current.yaw = -pi + 0.1;
    simulation.previous.pitch = -0.1;
    simulation.current.pitch = 0.1;
    simulation.previous.wheelAngle[0] = pi - 0.2;
    simulation.current.wheelAngle[0] = -pi + 0.2;
    simulation.accumulator = Simulation::fixedStep * 0.5;
    const auto halfway = simulation.interpolated();
    near(halfway.position.x, 4.0, 1.0e-12, "Render interpolation X midpoint");
    near(halfway.position.z, 7.0, 1.0e-12, "Render interpolation Z midpoint");
    near(std::abs(halfway.yaw), pi, 1.0e-12, "Heading interpolation takes shortest arc through pi");
    near(std::abs(halfway.wheelAngle[0]), pi, 1.0e-12, "Wheel interpolation wraps correctly");
    near(halfway.pitch, 0.0, 1.0e-12, "Suspension pose interpolation");
    near(simulation.current.position.x, 6.0, 0.0, "Rendering must not mutate physics");
    simulation.accumulator = 0.0;
    near(simulation.interpolated().position.x, 2.0, 0.0, "Zero alpha yields previous transform");
}

void stalledFrames() {
    Simulation simulation;
    const DriverInput input{1.0, 0.0, 0.0, false, false};
    const auto count = simulation.advance(60.0, input);
    require(count == Simulation::maxStepsPerFrame, "A long stall must cap work to twelve ticks");
    require(simulation.accumulator >= 0.0 && simulation.accumulator < Simulation::fixedStep,
            "Long stalls must not leave an unbounded catch-up backlog");
    require(simulation.ticks == 12, "A sixty-second stall may advance only the clamped 0.1 seconds");
    const auto saved = simulation.current;
    for (const double invalid : {-1.0, std::numeric_limits<double>::quiet_NaN(),
                                 std::numeric_limits<double>::infinity()}) {
        require(simulation.advance(invalid, input) == 0, "Invalid/negative frame times must be ignored");
        compareState(saved, simulation.current, 0.0);
    }
    require(simulation.advance(Simulation::fixedStep * 0.25, input) == 0,
            "Fractional frame time accumulates without partial physics steps");
    near(simulation.alpha(), 0.25, 1.0e-9, "Fractional render interpolation factor");
}

void deterministicReplay() {
    auto first = drift::resetVehicle();
    auto second = first;
    const Garage garage = drift::makeGarage();
    std::uint32_t randomState = 0x4D415A44U;
    const auto randomUnit = [&randomState]() {
        randomState = randomState * 1664525U + 1013904223U;
        return static_cast<double>(randomState >> 8U) / 16777216.0;
    };
    DriverInput input;
    for (std::size_t tick = 0; tick < 2400; ++tick) {
        if (tick % 40 == 0) {
            input.throttle = randomUnit();
            input.brake = randomUnit() < 0.15 ? 0.4 : 0.0;
            input.steer = randomUnit() * 2.0 - 1.0;
            input.handbrake = randomUnit() < 0.12;
        }
        drift::stepVehicle(first, input, garage, VehicleConfig{}, Simulation::fixedStep);
        drift::stepVehicle(second, input, garage, VehicleConfig{}, Simulation::fixedStep);
        require(drift::isFinite(first), "Seeded long-running replay must remain finite");
        compareState(first, second, 0.0);
        near(totalLoad(first.loads), 1270.0 * 9.81, 1.0e-7,
             "Every replay step must conserve total normal load");
        for (const double load : first.loads) {
            require(load >= 0.0, "No replay wheel can carry negative normal load");
        }
    }
}

struct Test {
    std::string_view name;
    void (*run)();
};
constexpr std::array tests{
    Test{"loads_static", loadsStatic}, Test{"loads_longitudinal", loadsLongitudinal},
    Test{"loads_lateral", loadsLateral}, Test{"loads_extreme", loadsExtreme},
    Test{"tire_slip", tireSlip}, Test{"tire_zero", tireZero},
    Test{"tire_low_speed", tireLowSpeed}, Test{"tire_saturation", tireSaturation},
    Test{"pillar_detection", pillarDetection}, Test{"pillar_mtv", pillarMtv},
    Test{"wall_contacts", wallContacts}, Test{"collision_pillar_fast", collisionPillarFast},
    Test{"camera_clearance", cameraClearance},
    Test{"collision_wall_fast", collisionWallFast}, Test{"collision_deflection", collisionDeflection},
    Test{"acceleration_braking", accelerationBraking}, Test{"drift_recovery", driftRecovery},
    Test{"reset_invariants", resetInvariants}, Test{"fixed_cadence", fixedCadence},
    Test{"interpolation", interpolation}, Test{"stalled_frames", stalledFrames},
    Test{"deterministic_replay", deterministicReplay}
};
} // namespace

int main(int argc, char* argv[]) {
    const std::string_view selected = argc > 1 ? std::string_view(argv[1]) : std::string_view{};
    std::size_t executed = 0;
    std::size_t failed = 0;
    for (const Test& test : tests) {
        if (!selected.empty() && selected != test.name) {
            continue;
        }
        ++executed;
        try {
            test.run();
            std::cout << "PASS " << test.name << '\n';
        } catch (const std::exception& error) {
            ++failed;
            std::cerr << "FAIL " << test.name << ": " << error.what() << '\n';
        }
    }
    if (executed == 0) {
        std::cerr << "Unknown test: " << selected << '\n';
        return 2;
    }
    std::cout << executed - failed << '/' << executed << " tests passed\n";
    return failed == 0 ? 0 : 1;
}
