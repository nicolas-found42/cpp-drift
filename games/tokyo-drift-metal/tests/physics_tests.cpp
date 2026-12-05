#include "drift/physics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using drift::Config;
using drift::Controls;
using drift::Garage;
using drift::VehicleState;
constexpr double dt = drift::FixedStepper::fixedStep;
constexpr double pi = std::numbers::pi_v<double>;
std::size_t assertions{};

void require(bool result, std::string_view message) {
    ++assertions;
    if (!result) { throw std::runtime_error(std::string(message)); }
}
void near(double actual, double expected, double tolerance, std::string_view message) {
    require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}
Garage openLot() { Garage lot; lot.halfX = 10000.0; lot.halfZ = 10000.0; return lot; }
VehicleState rolling(double velocity) {
    VehicleState state = drift::initialState();
    state.position = {};
    state.velocity = {velocity, 0.0};
    for (auto& wheel : state.wheels) { wheel.angularVelocity = velocity / Config{}.wheelRadius; }
    return state;
}
double beta(const VehicleState& state) {
    const drift::Vec2 f = drift::forward(state.heading);
    return std::atan2(drift::dot(state.velocity, drift::perpendicular(f)), drift::dot(state.velocity, f));
}
void simulate(VehicleState& state, Controls controls, int ticks, const Garage& garage = openLot()) {
    for (int i = 0; i < ticks; ++i) { drift::step(state, controls, garage, dt); }
}
void checkFinite(const VehicleState& state) {
    require(std::isfinite(state.position.x) && std::isfinite(state.position.z), "position must be finite");
    require(std::isfinite(state.velocity.x) && std::isfinite(state.velocity.z), "velocity must be finite");
    require(std::isfinite(state.heading) && std::isfinite(state.yawRate), "heading/yaw must be finite");
    require(std::isfinite(state.pitch) && std::isfinite(state.roll), "suspension pose must be finite");
    require(std::isfinite(state.rpm) && state.rpm >= 949.99, "RPM must be finite and above idle");
    double total{};
    for (const auto& wheel : state.wheels) {
        require(std::isfinite(wheel.normalLoad) && wheel.normalLoad >= 0.0, "normal loads must be finite/nonnegative");
        require(std::isfinite(wheel.slipRatio) && std::isfinite(wheel.slipAngle), "slip must be finite");
        require(std::isfinite(wheel.angularVelocity) && std::isfinite(wheel.rotationAngle), "wheel motion must be finite");
        total += wheel.normalLoad;
    }
    near(total, Config{}.mass * Config{}.gravity, 1.0e-8, "all four loads must sum to vehicle weight");
}
void checkSeparated(const VehicleState& state, const Garage& garage) {
    for (const auto& pillar : garage.pillars) { require(!drift::pillarContact(state, pillar).hit, "car still overlaps a pillar"); }
    for (const auto& contact : drift::wallContacts(state, garage)) { require(!contact.hit, "car still overlaps perimeter wall"); }
}

void staticAndLongitudinalLoads() {
    const Config config;
    const double weight = config.mass * config.gravity;
    const auto neutral = drift::normalLoads(0.0, 0.0);
    const double front = weight * config.rearDistance / config.wheelbase;
    near(neutral[0] + neutral[1], front, 1.0e-9, "static front axle lever-arm load");
    near(neutral[0], neutral[1], 1.0e-12, "static left/right symmetry");
    const auto acceleration = drift::normalLoads(5.0, 0.0);
    const auto braking = drift::normalLoads(-5.0, 0.0);
    const double expectedTransfer = config.mass * 5.0 * config.cgHeight / config.wheelbase;
    near(front - acceleration[0] - acceleration[1], expectedTransfer, 1.0e-9, "acceleration moves load rearward by m*a*h/L");
    near(braking[0] + braking[1] - front, expectedTransfer, 1.0e-9, "braking moves load forward by m*a*h/L");
    require(acceleration[2] > neutral[2] && braking[2] < neutral[2], "rear axle must respond opposite front");
}
void lateralLoads() {
    const Config config;
    const auto rightTurn = drift::normalLoads(0.0, 6.0);
    const auto leftTurn = drift::normalLoads(0.0, -6.0);
    const double left = rightTurn[0] + rightTurn[2];
    const double right = rightTurn[1] + rightTurn[3];
    near(left - right, 2.0 * config.mass * 6.0 * config.cgHeight / config.track, 1.0e-8,
         "lateral moment shifts load to outside wheels");
    require(rightTurn[0] > rightTurn[1] && rightTurn[2] > rightTurn[3], "both outside tires gain load");
    near(rightTurn[0], leftTurn[1], 1.0e-10, "turn reversal mirrors front loads");
    near(rightTurn[2], leftTurn[3], 1.0e-10, "turn reversal mirrors rear loads");
}
void extremeLoadsAndNaNs() {
    constexpr std::array<double, 9> accelerations{-1.0e12, -100.0, -10.0, 0.0, 10.0, 100.0, 1.0e12,
        std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
    for (const double ax : accelerations) {
        for (const double az : accelerations) {
            const auto loads = drift::normalLoads(ax, az);
            double total = 0.0;
            for (const double load : loads) { require(std::isfinite(load) && load >= 0.0, "extreme loads must stay finite and nonnegative"); total += load; }
            near(total, Config{}.mass * Config{}.gravity, 1.0e-8, "clamping must conserve total weight");
        }
    }
}
void dynamicLoadTransfer() {
    VehicleState car = drift::initialState();
    simulate(car, {0.6, 0.0, 0.0, 0.0}, 240);
    require(car.longitudinalAccel > 2.0, "throttle produces meaningful acceleration");
    require(car.wheels[2].normalLoad + car.wheels[3].normalLoad > car.wheels[0].normalLoad + car.wheels[1].normalLoad,
            "acceleration makes rear axle heavier");
    require(car.pitch > 0.01, "acceleration raises nose through suspension response");
    car = rolling(18.0);
    simulate(car, {0.0, 0.6, 0.0, 0.0}, 80);
    require(car.longitudinalAccel < -3.0 && car.pitch < -0.01, "braking shifts load and pitches nose down");
    require(car.wheels[0].normalLoad > drift::normalLoads(0.0, 0.0)[0], "dynamic braking increases front load");
    car = rolling(12.0);
    simulate(car, {0.15, 0.0, 0.16, 0.0}, 80);
    require(car.lateralAccel > 2.0, "cornering produces lateral acceleration");
    require(car.wheels[0].normalLoad > car.wheels[1].normalLoad, "dynamic cornering loads outside front tire");
    require(car.roll < -0.01, "cornering body roll follows lateral loading");
    checkFinite(car);
}

void slipDefinitions() {
    const auto slip = drift::tireSlip(10.0, 2.0, 12.0);
    near(slip.ratio, 2.0 / std::hypot(10.0, 1.5), 1.0e-12, "longitudinal slip ratio includes smooth low-speed denominator");
    near(slip.angle, std::atan2(2.0, std::hypot(10.0, 1.5)), 1.0e-12, "slip angle uses tire lateral point velocity");
    near(drift::tireSlip(10.0, 0.0, 10.0).ratio, 0.0, 0.0, "pure rolling has zero slip");
    const auto reverse = drift::tireSlip(-10.0, -2.0, -12.0);
    near(reverse.ratio, -slip.ratio, 1.0e-12, "reverse slip mirrors forward");
    near(reverse.angle, -slip.angle, 1.0e-12, "reverse lateral velocity keeps opposing force sign");
    const auto force = drift::tireForce(slip, 3000.0);
    require(force.x > 0.0 && force.z < 0.0, "traction accelerates wheel direction and lateral force opposes slip");
}
void zeroSpeedStability() {
    for (const double velocity : {-1.0e-6, -1.0e-12, 0.0, 1.0e-12, 1.0e-6}) {
        const auto slip = drift::tireSlip(velocity, velocity, 0.0);
        const auto force = drift::tireForce(slip, 3000.0);
        require(std::isfinite(slip.ratio) && std::isfinite(slip.angle), "zero-crossing slip must be finite");
        require(drift::length(force) < 0.05, "tiny zero-crossing velocities must not spike tire force");
    }
    VehicleState car = drift::initialState();
    const auto original = car.position;
    simulate(car, {}, 1200);
    near(drift::length(car.position - original), 0.0, 1.0e-12, "idle car must not creep");
    near(drift::speed(car), 0.0, 1.0e-12, "idle speed stays zero");
    checkFinite(car);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto bad = drift::tireSlip(nan, nan, nan);
    near(bad.ratio, 0.0, 0.0, "nonfinite tire input falls back to stable rest");
    near(bad.angle, 0.0, 0.0, "nonfinite lateral input falls back to stable rest");
}
void peakGripAndCombinedSlip() {
    constexpr double load = 3000.0;
    constexpr double friction = 1.02;
    const auto peak = drift::tireForce({0.1, 0.0}, load, friction);
    const auto sliding = drift::tireForce({0.8, 0.0}, load, friction);
    near(peak.x, load * friction, 1.0e-10, "peak grip reaches friction capacity");
    require(sliding.x < 0.85 * peak.x && sliding.x > 0.79 * peak.x, "post-peak tire retains controllable sliding grip");
    const auto left = drift::tireForce({0.1 - 1.0e-6, 0.0}, load, friction);
    const auto right = drift::tireForce({0.1 + 1.0e-6, 0.0}, load, friction);
    require(drift::length(left - right) < 0.01, "peak/sliding transition is continuous");
    for (int i = -30; i <= 30; ++i) {
        for (int j = -30; j <= 30; ++j) {
            const auto force = drift::tireForce({static_cast<double>(i) * 0.05, static_cast<double>(j) * 0.04}, load, friction);
            require(drift::length(force) <= load * friction + 1.0e-8, "combined longitudinal/lateral force respects one friction circle");
        }
    }
    const auto noLoad = drift::tireForce({1.0, 0.5}, 0.0);
    near(drift::length(noLoad), 0.0, 0.0, "unloaded tire cannot exert force");
}
void launchBrakeAndReverse() {
    VehicleState car = drift::initialState();
    simulate(car, {0.6, 0.0, 0.0, 0.0}, 360);
    require(car.velocity.x > 10.0 && std::abs(car.velocity.z) < 1.0e-9, "RWD launch accelerates straight without lateral artifacts");
    simulate(car, {0.0, 0.8, 0.0, 0.0}, 600);
    require(drift::speed(car) < 0.06, "braking stops the car without oscillation");
    checkFinite(car);
    drift::reset(car);
    simulate(car, {-0.4, 0.0, 0.0, 0.0}, 240);
    require(car.velocity.x < -3.0 && car.gear == -1, "negative throttle reverses out of parking spaces");
    require(car.rpm > 950.0, "reverse produces positive engine RPM");
    checkFinite(car);
}
void driftAndCountersteer() {
    VehicleState car = rolling(15.0);
    for (int i = 0; i < 90; ++i) {
        drift::step(car, {0.7, 0.0, 0.48, i < 30 ? 0.6 : 0.0}, openLot(), dt);
    }
    require(car.drifting && std::abs(beta(car)) > 0.17, "power and handbrake initiate an actual oversteer slide");
    require(car.yawRate > 0.8 && car.driftScore > 1.0, "sliding car rotates and earns drift score");
    const double initialSpeed = drift::speed(car);
    // Countersteer, then unwind: holding opposite lock indefinitely correctly
    // initiates an opposite-direction drift instead of magically stabilizing.
    simulate(car, {0.12, 0.0, -0.8, 0.0}, 60);
    simulate(car, {0.12, 0.0, 0.0, 0.0}, 120);
    require(std::abs(beta(car)) < 0.02, "countersteer and unwind recover alignment");
    require(std::abs(car.yawRate) < 0.03, "countersteer recovery settles yaw");
    require(drift::speed(car) > initialSpeed * 0.85, "recovery preserves useful forward speed");
    require(!car.drifting, "recovered car exits drift state");
    checkFinite(car);
}
void steeringSymmetryAndLongRun() {
    VehicleState right = rolling(10.0);
    VehicleState left = right;
    simulate(right, {0.2, 0.0, 0.16, 0.0}, 120);
    simulate(left, {0.2, 0.0, -0.16, 0.0}, 120);
    require(right.heading > 0.2 && left.heading < -0.2, "both steering directions turn correctly");
    near(right.heading, -left.heading, 1.0e-10, "mirrored steering produces mirrored heading");
    near(right.position.z, -left.position.z, 1.0e-9, "mirrored steering produces mirrored trajectory");
    VehicleState car = drift::initialState();
    const Garage garage = drift::makeGarage();
    for (int tick = 0; tick < 7200; ++tick) {
        const double phase = static_cast<double>(tick) * 0.013;
        drift::step(car, {0.55, tick % 1800 > 1600 ? 0.7 : 0.0, std::sin(phase), tick % 1000 < 90 ? 0.7 : 0.0}, garage, dt);
        if (tick % 60 == 0) { checkFinite(car); checkSeparated(car, garage); }
    }
}

void orientedPillarSAT() {
    VehicleState car = rolling(0.0);
    const drift::Pillar pillar{{0.0, 0.0}, {0.65, 0.65}};
    car.position = {2.6, 0.0};
    require(drift::pillarContact(car, pillar).hit, "axis-aligned front overlap detected");
    car.heading = 0.5 * pi;
    require(!drift::pillarContact(car, pillar).hit, "rotating long axis away removes overlap");
    car.heading = 0.25 * pi;
    car.position = {1.8, 1.8};
    const auto contact = drift::pillarContact(car, pillar);
    require(contact.hit && contact.depth > 0.0, "rotated corner overlap detected with SAT");
    near(drift::length(contact.normal), 1.0, 1.0e-12, "MTV normal is unit length");
    const auto origin = car.position;
    car.position += contact.normal * (contact.depth + 1.0e-6);
    require(!drift::pillarContact(car, pillar).hit, "minimum translation fully separates oriented shapes");
    car.position = origin + contact.normal * (contact.depth * 0.99);
    require(drift::pillarContact(car, pillar).hit, "shorter translation remains intersecting");
    car.position = {3.0, 3.0};
    require(!drift::pillarContact(car, pillar).hit, "distant oriented shape does not collide");
}
void wallDetectionAndMTV() {
    const Garage garage = drift::makeGarage();
    VehicleState car = rolling(0.0);
    car.position = {43.0, 29.0};
    car.heading = pi / 4.0;
    const auto contacts = drift::wallContacts(car, garage);
    require(contacts[0].hit && contacts[2].hit, "rotated car detects both walls at perimeter corner");
    require(!contacts[1].hit && !contacts[3].hit, "opposite walls do not collide");
    drift::resolveCollisions(car, garage);
    checkSeparated(car, garage);
    for (const drift::Vec2 position : {drift::Vec2{43.0, 0.0}, drift::Vec2{-43.0, 0.0},
                                      drift::Vec2{0.0, 29.5}, drift::Vec2{0.0, -29.5}}) {
        car = rolling(0.0);
        car.position = position;
        bool hit = false;
        for (const auto& contact : drift::wallContacts(car, garage)) { hit = hit || contact.hit; }
        require(hit, "all four perimeter walls are active");
        drift::resolveCollisions(car, garage);
        checkSeparated(car, garage);
    }
}
void highSpeedPillar() {
    Garage garage = openLot();
    garage.pillars.push_back({{0.0, 0.0}, {0.08, 0.08}});
    VehicleState car = rolling(220.0);
    car.position = {-7.0, 0.0};
    drift::step(car, {}, garage, 0.05);
    require(car.position.x < -2.2, "220 m/s car cannot tunnel through thin pillar");
    require(car.velocity.x < 0.0 && car.collisions > 0U, "head-on pillar impulse reverses incoming normal velocity");
    checkSeparated(car, garage);
    checkFinite(car);
}
void highSpeedWall() {
    const Garage garage = drift::makeGarage();
    VehicleState car = rolling(180.0);
    car.position = {38.0, 0.0};
    drift::step(car, {}, garage, 0.08);
    require(car.position.x < garage.halfX - Config{}.halfLength, "180 m/s car stays within perimeter");
    require(car.velocity.x < 0.0 && car.collisions > 0U, "wall impact reflects normal velocity");
    checkSeparated(car, garage);
    checkFinite(car);
}
void glancingImpulseAndRotation() {
    Garage garage = openLot();
    garage.pillars.push_back({{0.0, 0.0}, {0.65, 0.65}});
    VehicleState car = rolling(80.0);
    car.position = {-5.5, 1.3};
    const double initialEnergy = 0.5 * Config{}.mass * drift::speed(car) * drift::speed(car);
    drift::step(car, {}, garage, 0.07);
    require(car.collisions > 0U, "glancing front corner registers impact");
    require(std::abs(car.yawRate) > 0.1, "off-center collision transfers angular impulse");
    const double energy = 0.5 * Config{}.mass * drift::speed(car) * drift::speed(car)
                        + 0.5 * Config{}.yawInertia * car.yawRate * car.yawRate;
    require(energy < initialEnergy, "dissipative impact cannot create kinetic energy");
    checkSeparated(car, garage);
    checkFinite(car);
}
void rotatingPillarImpact() {
    Garage garage = openLot();
    garage.pillars.push_back({{1.55, 1.55}, {0.1, 0.1}});
    VehicleState car = rolling(0.0);
    car.yawRate = 8.0;
    require(!drift::pillarContact(car, garage.pillars[0]).hit, "rotating case begins outside pillar");
    drift::step(car, {}, garage, 0.1);
    require(car.collisions > 0U, "rotating car corner cannot sweep through a thin pillar");
    require(std::abs(car.yawRate) < 8.0, "rotating impact dissipates angular motion");
    checkSeparated(car, garage);
    checkFinite(car);
}
void resetInvariants() {
    VehicleState car = rolling(15.0);
    simulate(car, {0.8, 0.0, 0.5, 0.5}, 240);
    car.collisions = 7U;
    drift::reset(car);
    const auto fresh = drift::initialState();
    near(car.position.x, fresh.position.x, 0.0, "reset restores spawn X");
    near(car.position.z, 0.0, 0.0, "reset restores spawn Z");
    near(drift::speed(car), 0.0, 0.0, "reset clears velocity");
    near(car.yawRate + car.heading + car.steering + car.pitch + car.roll, 0.0, 0.0, "reset clears rotations and suspension");
    near(car.longitudinalAccel + car.lateralAccel + car.pitchVelocity + car.rollVelocity, 0.0, 0.0, "reset clears transient suspension state");
    require(car.collisions == 0U && car.tick == 0U && !car.drifting, "reset clears counters and drift flag");
    near(car.driftScore + car.driftSeconds, 0.0, 0.0, "reset clears drift history");
    for (const auto& wheel : car.wheels) { near(wheel.angularVelocity + wheel.rotationAngle + wheel.slipRatio + wheel.slipAngle, 0.0, 0.0, "reset clears wheel motion"); }
    checkFinite(car);
    checkSeparated(car, drift::makeGarage());
}

void exactRepeatability() {
    const Garage garage = drift::makeGarage();
    VehicleState first = drift::initialState();
    VehicleState second = first;
    for (int tick = 0; tick < 1800; ++tick) {
        const Controls input{0.6, tick % 700 > 600 ? 0.5 : 0.0,
                             std::sin(static_cast<double>(tick) * 0.01) * 0.6, tick % 400 < 30 ? 0.5 : 0.0};
        drift::step(first, input, garage, dt);
        drift::step(second, input, garage, dt);
    }
    require(first.position.x == second.position.x && first.position.z == second.position.z,
            "identical input stream gives bit-identical positions on same build");
    require(first.velocity.x == second.velocity.x && first.velocity.z == second.velocity.z
            && first.heading == second.heading && first.yawRate == second.yawRate, "replay state is exactly deterministic");
    require(first.driftScore == second.driftScore && first.collisions == second.collisions && first.tick == second.tick,
            "replay counters match exactly");
}
void displayRateIndependentAccumulator() {
    const Garage garage = openLot();
    VehicleState at60 = drift::initialState();
    VehicleState at120 = at60;
    VehicleState previous60 = at60;
    VehicleState previous120 = at120;
    drift::FixedStepper sixty;
    drift::FixedStepper oneTwenty;
    const Controls input{0.5, 0.0, 0.13, 0.0};
    for (int frame = 0; frame < 300; ++frame) { static_cast<void>(sixty.advance(1.0 / 60.0, previous60, at60, input, garage)); }
    for (int frame = 0; frame < 600; ++frame) { static_cast<void>(oneTwenty.advance(1.0 / 120.0, previous120, at120, input, garage)); }
    require(at60.tick == 600U && at120.tick == 600U, "60 Hz and 120 Hz execute exactly 120 physics ticks per second");
    require(at60.position.x == at120.position.x && at60.position.z == at120.position.z && at60.heading == at120.heading,
            "render cadence cannot change simulation trajectory");
    near(sixty.alpha(), 0.0, 1.0e-10, "60 Hz accumulator consumes exact steps");
    near(oneTwenty.alpha(), 0.0, 1.0e-10, "120 Hz accumulator consumes exact steps");
    VehicleState irregular = drift::initialState();
    VehicleState previous = irregular;
    drift::FixedStepper irregularStepper;
    for (int frame = 0; frame < 300; ++frame) {
        const double fraction = frame % 2 == 0 ? 0.37 : 1.63;
        static_cast<void>(irregularStepper.advance(fraction / 60.0, previous, irregular, input, garage));
    }
    require(irregular.tick == at60.tick && irregular.position.x == at60.position.x && irregular.position.z == at60.position.z,
            "jittered display timing with same elapsed time has same physics state");
}
void stallsInterpolationAndAccumulatorReset() {
    const Garage garage = openLot();
    VehicleState car = drift::initialState();
    VehicleState previous = car;
    drift::FixedStepper stepper;
    const int steps = stepper.advance(5.0, previous, car, {0.5, 0.0, 0.0, 0.0}, garage);
    require(steps == 12 && car.tick == 12U, "multi-second frame stall is clamped to twelve steps");
    require(stepper.alpha() >= 0.0 && stepper.alpha() < 1.0, "clamped accumulator retains bounded interpolation fraction");
    const auto tick = car.tick;
    require(stepper.advance(-1.0, previous, car, {}, garage) == 0 && car.tick == tick, "negative frame delta cannot rewind simulation");
    require(stepper.advance(std::numeric_limits<double>::quiet_NaN(), previous, car, {}, garage) == 0,
            "NaN frame delta cannot poison accumulator");
    static_cast<void>(stepper.advance(dt * 0.5, previous, car, {}, garage));
    near(stepper.alpha(), 0.5, 1.0e-10, "half-step frame interpolates halfway");
    stepper.clear();
    near(stepper.alpha(), 0.0, 0.0, "reset clears accumulated partial time");
    previous = drift::initialState();
    car = previous;
    previous.position = {0.0, 2.0};
    car.position = {2.0, 6.0};
    previous.heading = 179.0 * pi / 180.0;
    car.heading = -179.0 * pi / 180.0;
    const auto middle = drift::interpolate(previous, car, 0.5);
    near(middle.position.x, 1.0, 1.0e-12, "interpolated transform X is linear");
    near(middle.position.z, 4.0, 1.0e-12, "interpolated transform Z is linear");
    near(std::abs(middle.heading), pi, 1.0e-12, "heading interpolation crosses wrap through shortest arc");
}

struct Test { std::string_view group; std::string_view name; void (*run)(); };
constexpr std::array<Test, 20> tests{{
    {"weight", "static and longitudinal moment balance", staticAndLongitudinalLoads},
    {"weight", "lateral moment balance", lateralLoads},
    {"weight", "conservative extreme/NaN load clamping", extremeLoadsAndNaNs},
    {"weight", "dynamic acceleration, braking, and body roll", dynamicLoadTransfer},
    {"tire", "longitudinal/lateral slip definitions", slipDefinitions},
    {"tire", "zero speed and low speed stability", zeroSpeedStability},
    {"tire", "peak grip, smooth slide, combined friction circle", peakGripAndCombinedSlip},
    {"tire", "launch, braking stop, and reverse", launchBrakeAndReverse},
    {"tire", "oversteer initiation and countersteer recovery", driftAndCountersteer},
    {"tire", "steering symmetry and 60-second stress trajectory", steeringSymmetryAndLongRun},
    {"collision", "oriented pillar SAT and minimum translation", orientedPillarSAT},
    {"collision", "all perimeter walls and corner separation", wallDetectionAndMTV},
    {"collision", "220 m/s thin-pillar anti-tunneling", highSpeedPillar},
    {"collision", "180 m/s perimeter anti-tunneling", highSpeedWall},
    {"collision", "off-center angular impulse and dissipation", glancingImpulseAndRotation},
    {"collision", "rotating corner sweep against thin pillar", rotatingPillarImpact},
    {"collision", "complete reset invariants", resetInvariants},
    {"determinism", "identical input replay", exactRepeatability},
    {"determinism", "60/120 Hz and jittered accumulator equivalence", displayRateIndependentAccumulator},
    {"determinism", "stall cap, angle interpolation, accumulator reset", stallsInterpolationAndAccumulatorReset}
}};
} // namespace

int main(int argc, char** argv) {
    const std::string_view requested = argc > 1 ? std::string_view(argv[1]) : "all";
    std::size_t executed{};
    std::size_t failures{};
    for (const Test& test : tests) {
        if (requested != "all" && requested != test.group) { continue; }
        ++executed;
        try { test.run(); std::cout << "PASS  " << test.group << " / " << test.name << '\n'; }
        catch (const std::exception& error) {
            ++failures;
            std::cerr << "FAIL  " << test.group << " / " << test.name << ": " << error.what() << '\n';
        }
    }
    if (executed == 0U) { std::cerr << "Unknown group: " << requested << '\n'; return 2; }
    std::cout << executed << " cases, " << assertions << " assertions, " << failures << " failures\n";
    return failures == 0U ? 0 : 1;
}
