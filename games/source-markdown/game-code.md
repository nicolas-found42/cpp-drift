```python
import shutil, subprocess, platform
print("OS:", platform.platform())
for tool in ["g++", "clang++", "cmake", "ninja", "make", "git"]:
    print(tool, "->", shutil.which(tool))


```

```text
OS: Linux-4.19.0-gvisor-x86_64-with-glibc2.36
g++ -> /usr/bin/g++
clang++ -> None
cmake -> None
ninja -> None
make -> None
git -> None


```

```python
import os
import subprocess
import zipfile

ROOT = "/tmp/tokyo_rx7_drift"
os.makedirs(f"{ROOT}/src", exist_ok=True)
os.makedirs(f"{ROOT}/tests", exist_ok=True)

files = {}

# -----------------------------------------------------------------------------
# CMakeLists.txt
# -----------------------------------------------------------------------------
files["CMakeLists.txt"] = r'''cmake_minimum_required(VERSION 3.16)
project(TokyoRX7Drift LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

# Try system-installed raylib first; otherwise fetch Raylib 5.5 automatically.
find_package(raylib 5.0 QUIET)
if(NOT raylib_FOUND)
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(BUILD_GAMES OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        raylib
        GIT_REPOSITORY https://github.com/raysan5/raylib.git
        GIT_TAG 5.5
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(raylib)
endif()

# Core platform-independent simulation, audio DSP, garage geometry, and HUD layout
add_library(rx7_core STATIC
    src/garage.cpp
    src/car_physics.cpp
    src/audio_synth.cpp
    src/hud_layout.cpp
)
target_include_directories(rx7_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(MSVC)
    target_compile_options(rx7_core PRIVATE /W4)
else()
    target_compile_options(rx7_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Native playable game executable
add_executable(tokyo_rx7_drift
    src/renderer.cpp
    src/main.cpp
)
target_link_libraries(tokyo_rx7_drift PRIVATE rx7_core raylib)

if(APPLE)
    target_link_libraries(tokyo_rx7_drift PRIVATE
        "-framework IOKit"
        "-framework Cocoa"
        "-framework OpenGL"
    )
elseif(WIN32)
    target_link_libraries(tokyo_rx7_drift PRIVATE winmm)
endif()

# Automated headless test suite (physics, collisions, restart, HUD scaling, z-layers, audio)
enable_testing()
add_executable(rx7_drift_tests tests/test_suite.cpp)
target_link_libraries(rx7_drift_tests PRIVATE rx7_core)
add_test(NAME RX7DriftTests COMMAND rx7_drift_tests)
'''

# -----------------------------------------------------------------------------
# src/math_types.hpp
# -----------------------------------------------------------------------------
files["src/math_types.hpp"] = r'''#pragma once

#include <algorithm>
#include <cmath>

namespace rx7 {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717959647692f;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kRadToDeg = 180.0f / kPi;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
    Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
    Vec2& operator-=(const Vec2& o) { x -= o.x; y -= o.y; return *this; }
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float Dot(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
inline float LengthSq(const Vec2& v) { return v.x * v.x + v.y * v.y; }
inline float Length(const Vec2& v) { return std::sqrt(LengthSq(v)); }

inline Vec2 Normalize(const Vec2& v) {
    float len = Length(v);
    if (len < 1e-6f) return {0.0f, 0.0f};
    return {v.x / len, v.y / len};
}

inline float Clamp(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline float Lerp(float a, float b, float t) {
    return a + (b - a) * t;
}

inline float MoveToward(float current, float target, float maxDelta) {
    if (std::fabs(target - current) <= maxDelta) return target;
    return current + (target > current ? maxDelta : -maxDelta);
}

inline float WrapAngle(float rad) {
    while (rad > kPi) rad -= kTwoPi;
    while (rad < -kPi) rad += kTwoPi;
    return rad;
}

} // namespace rx7
'''

# -----------------------------------------------------------------------------
# src/garage.hpp
# -----------------------------------------------------------------------------
files["src/garage.hpp"] = r'''#pragma once

#include "math_types.hpp"
#include <vector>

namespace rx7 {

// Explicit non-coplanar vertical layering constants to eliminate z-fighting.
namespace GarageLayers {
constexpr float kFloorY          = 0.000f;
constexpr float kMarkingY        = 0.014f; // Painted bay lines, arrows, zones
constexpr float kSkidY           = 0.026f; // Dynamic rubber skidmarks
constexpr float kCurbHeight      = 0.160f; // Raised concrete curb collars
constexpr float kCeilingY        = 4.700f; // Garage ceiling deck
constexpr float kWallHeight      = 1.350f; // Perimeter concrete parapet height
constexpr float kStripeOutset    = 0.016f; // Offset of hazard stripes from solid faces
constexpr float kClipNear        = 0.250f; // Tight depth buffer near plane
constexpr float kClipFar         = 320.0f; // Tight depth buffer far plane
} // namespace GarageLayers

struct BoxObstacle {
    Vec2 center;
    Vec2 halfSize;
    float height = 4.7f;
    bool isPillar = true; // Structural ceiling-to-floor column vs low curb island
};

struct CeilingLight {
    Vec2 pos;
    float length = 4.2f;
    bool warmTint = false;
};

struct ParkingMarking {
    Vec2 center;
    Vec2 size;
    float rotationDeg = 0.0f;
    bool isAccentYellow = false;
};

struct CollisionResult {
    bool hit = false;
    Vec2 correction{0.0f, 0.0f};
    Vec2 normal{0.0f, 0.0f};
    Vec2 contactPoint{0.0f, 0.0f};
    float penetration = 0.0f;
    bool hitPillar = false;
};

class TokyoGarage {
public:
    TokyoGarage();

    float HalfWidth() const { return halfWidth_; }
    float HalfLength() const { return halfLength_; }
    Vec2 SpawnPosition() const { return spawnPos_; }
    float SpawnYaw() const { return spawnYaw_; }

    const std::vector<BoxObstacle>& Obstacles() const { return obstacles_; }
    const std::vector<CeilingLight>& Lights() const { return lights_; }
    const std::vector<ParkingMarking>& Markings() const { return markings_; }

    // Resolves an oriented car footprint against perimeter walls and all pillars/islands.
    // Returns aggregate collision info (deepest impact normal & total depenetration).
    CollisionResult ResolveCarFootprint(
        Vec2& pos,
        float yaw,
        float carHalfLength,
        float carHalfWidth) const;

    // Distance from car center to nearest structural pillar surface (for drift proximity bonus).
    float NearestPillarClearance(const Vec2& pos, float carRadius) const;

private:
    float halfWidth_ = 46.0f;  // 92m total X span
    float halfLength_ = 32.0f; // 64m total Z span
    Vec2 spawnPos_{-31.0f, 18.0f};
    float spawnYaw_ = 0.0f;    // Facing +X down the main straightaway

    std::vector<BoxObstacle> obstacles_;
    std::vector<CeilingLight> lights_;
    std::vector<ParkingMarking> markings_;
};

} // namespace rx7
'''

# -----------------------------------------------------------------------------
# src/garage.cpp
# -----------------------------------------------------------------------------
files["src/garage.cpp"] = r'''#include "garage.hpp"

#include <array>
#include <cmath>
#include <limits>

namespace rx7 {

TokyoGarage::TokyoGarage() {
    // Structural pillars arranged in a spacious 4x2 grid for sweeping drifts,
    // figure-eights, and tight pillar-clip transitions.
    const float pillarXs[4] = {-24.0f, -8.0f, 8.0f, 24.0f};
    const float pillarZs[2] = {-10.0f, 10.0f};

    for (float px : pillarXs) {
        for (float pz : pillarZs) {
            obstacles_.push_back({{px, pz}, {0.85f, 0.85f}, GarageLayers::kCeilingY, true});
        }
    }

    // Two central low concrete median islands to define hairpins and chicanes
    obstacles_.push_back({{-16.0f, 0.0f}, {3.2f, 0.85f}, 0.55f, false});
    obstacles_.push_back({{16.0f, 0.0f}, {3.2f, 0.85f}, 0.55f, false});

    // Overhead fluorescent ceiling strip lights across the deck
    const float lightXs[6] = {-36.0f, -22.0f, -8.0f, 8.0f, 22.0f, 36.0f};
    const float lightZs[3] = {-20.0f, 0.0f, 20.0f};
    for (int ix = 0; ix < 6; ++ix) {
        for (int iz = 0; iz < 3; ++iz) {
            lights_.push_back({{lightXs[ix], lightZs[iz]}, 5.2f, ((ix + iz) % 2 == 0)});
        }
    }

    // Outer perimeter lane guide lines (yellow Japanese drift-deck edge stripes)
    markings_.push_back({{0.0f, -29.8f}, {87.0f, 0.22f}, 0.0f, true});
    markings_.push_back({{0.0f, 29.8f}, {87.0f, 0.22f}, 0.0f, true});
    markings_.push_back({{-43.8f, 0.0f}, {0.22f, 59.8f}, 0.0f, true});
    markings_.push_back({{43.8f, 0.0f}, {0.22f, 59.8f}, 0.0f, true});

    // Inner lane center dashed lines along north & south sweepers
    for (float x = -34.0f; x <= 34.0f; x += 6.5f) {
        markings_.push_back({{x, 20.0f}, {3.0f, 0.16f}, 0.0f, false});
        markings_.push_back({{x, -20.0f}, {3.0f, 0.16f}, 0.0f, false});
    }

    // Parking bay dividers along top and bottom concrete margins
    for (float x = -38.0f; x <= 38.0f; x += 4.0f) {
        markings_.push_back({{x, -27.2f}, {0.14f, 4.8f}, 0.0f, false});
        markings_.push_back({{x, 27.2f}, {0.14f, 4.8f}, 0.0f, false});
    }

    // Central drift arena box outline between pillars
    markings_.push_back({{0.0f, 6.2f}, {12.0f, 0.18f}, 0.0f, true});
    markings_.push_back({{0.0f, -6.2f}, {12.0f, 0.18f}, 0.0f, true});
}

CollisionResult TokyoGarage::ResolveCarFootprint(
    Vec2& pos,
    float yaw,
    float carHalfLength,
    float carHalfWidth) const {
    CollisionResult result;
    const float c = std::cos(yaw);
    const float s = std::sin(yaw);
    const Vec2 fwd{c, s};
    const Vec2 right{-s, c};

    // 8-point perimeter sample (4 corners + 4 mid-edges) for accurate OBB vs AABB contact
    const std::array<Vec2, 8> localPts = {{
        { carHalfLength,  carHalfWidth},
        { carHalfLength, -carHalfWidth},
        {-carHalfLength,  carHalfWidth},
        {-carHalfLength, -carHalfWidth},
        { carHalfLength,  0.0f},
        {-carHalfLength,  0.0f},
        { 0.0f,           carHalfWidth},
        { 0.0f,          -carHalfWidth},
    }};

    const float wallMargin = 0.05f;
    const float maxWallX = halfWidth_ - wallMargin;
    const float maxWallZ = halfLength_ - wallMargin;

    for (int iter = 0; iter < 4; ++iter) {
        bool anyPenetration = false;

        // 1. Check outer garage perimeter walls
        for (const Vec2& lp : localPts) {
            Vec2 wp = pos + fwd * lp.x + right * lp.y;

            auto applyWallPush = [&](float pen, const Vec2& n) {
                if (pen > 0.0f) {
                    pos += n * pen;
                    result.correction += n * pen;
                    if (!result.hit || pen > result.penetration) {
                        result.hit = true;
                        result.normal = n;
                        result.contactPoint = wp;
                        result.penetration = pen;
                        result.hitPillar = false;
                    }
                    anyPenetration = true;
                }
            };

            if (wp.x > maxWallX)  applyWallPush(wp.x - maxWallX,  {-1.0f,  0.0f});
            if (wp.x < -maxWallX) applyWallPush(-maxWallX - wp.x, { 1.0f,  0.0f});
            if (wp.y > maxWallZ)  applyWallPush(wp.y - maxWallZ,  { 0.0f, -1.0f});
            if (wp.y < -maxWallZ) applyWallPush(-maxWallZ - wp.y, { 0.0f,  1.0f});
        }

        // 2. Check concrete pillars and islands (including curb collar radius)
        for (const BoxObstacle& obs : obstacles_) {
            const float pad = obs.isPillar ? 0.16f : 0.06f; // Include concrete base collar
            const float hx = obs.halfSize.x + pad;
            const float hz = obs.halfSize.y + pad;

            // Broadphase circle cull
            const float maxCarR = std::sqrt(carHalfLength * carHalfLength + carHalfWidth * carHalfWidth);
            const float maxObsR = std::sqrt(hx * hx + hz * hz);
            const Vec2 diff = pos - obs.center;
            if (LengthSq(diff) > (maxCarR + maxObsR + 0.5f) * (maxCarR + maxObsR + 0.5f)) {
                continue;
            }

            // Test car sample points inside obstacle AABB
            for (const Vec2& lp : localPts) {
                Vec2 wp = pos + fwd * lp.x + right * lp.y;
                float dx = wp.x - obs.center.x;
                float dz = wp.y - obs.center.y;

                if (std::fabs(dx) < hx && std::fabs(dz) < hz) {
                    float penX = hx - std::fabs(dx);
                    float penZ = hz - std::fabs(dz);
                    Vec2 n{0.0f, 0.0f};
                    float pen = 0.0f;
                    if (penX < penZ) {
                        n = {(dx >= 0.0f) ? 1.0f : -1.0f, 0.0f};
                        pen = penX;
                    } else {
                        n = {0.0f, (dz >= 0.0f) ? 1.0f : -1.0f};
                        pen = penZ;
                    }
                    pos += n * pen;
                    result.correction += n * pen;
                    if (!result.hit || pen > result.penetration) {
                        result.hit = true;
                        result.normal = n;
                        result.contactPoint = wp;
                        result.penetration = pen;
                        result.hitPillar = obs.isPillar;
                    }
                    anyPenetration = true;
                }
            }

            // Test obstacle corners inside car OBB (catches pillar corners hitting car flank)
            const std::array<Vec2, 4> obsCorners = {{
                {obs.center.x + hx, obs.center.y + hz},
                {obs.center.x + hx, obs.center.y - hz},
                {obs.center.x - hx, obs.center.y + hz},
                {obs.center.x - hx, obs.center.y - hz},
            }};
            for (const Vec2& oc : obsCorners) {
                Vec2 rel = oc - pos;
                float localX = Dot(rel, fwd);
                float localY = Dot(rel, right);
                if (std::fabs(localX) < carHalfLength && std::fabs(localY) < carHalfWidth) {
                    float penX = carHalfLength - std::fabs(localX);
                    float penY = carHalfWidth - std::fabs(localY);
                    Vec2 n{0.0f, 0.0f};
                    float pen = 0.0f;
                    if (penX < penY) {
                        n = fwd * ((localX >= 0.0f) ? -1.0f : 1.0f);
                        pen = penX;
                    } else {
                        n = right * ((localY >= 0.0f) ? -1.0f : 1.0f);
                        pen = penY;
                    }
                    pos += n * pen;
                    result.correction += n * pen;
                    if (!result.hit || pen > result.penetration) {
                        result.hit = true;
                        result.normal = n;
                        result.contactPoint = oc;
                        result.penetration = pen;
                        result.hitPillar = obs.isPillar;
                    }
                    anyPenetration = true;
                }
            }
        }

        if (!anyPenetration) break;
    }

    return result;
}

float TokyoGarage::NearestPillarClearance(const Vec2& pos, float carRadius) const {
    float best = std::numeric_limits<float>::max();
    for (const BoxObstacle& obs : obstacles_) {
        if (!obs.isPillar) continue;
        float dx = std::max(0.0f, std::fabs(pos.x - obs.center.x) - (obs.halfSize.x + 0.16f));
        float dz = std::max(0.0f, std::fabs(pos.y - obs.center.y) - (obs.halfSize.y + 0.16f));
        float dist = std::sqrt(dx * dx + dz * dz) - carRadius;
        if (dist < best) best = dist;
    }
    return best;
}

} // namespace rx7
'''

# -----------------------------------------------------------------------------
# src/car_physics.hpp
# -----------------------------------------------------------------------------
files["src/car_physics.hpp"] = r'''#pragma once

#include "garage.hpp"
#include "math_types.hpp"
#include <deque>
#include <vector>

namespace rx7 {

struct ControlInput {
    float throttle = 0.0f;   // 0..1
    float brake = 0.0f;      // 0..1 (also acts as reverse when nearly stopped)
    float steer = 0.0f;      // -1 (left) .. +1 (right)
    bool handbrake = false;
};

struct SkidSegment {
    Vec2 start;
    Vec2 end;
    float alpha = 0.0f; // 0..1 intensity
};

struct SmokePuff {
    Vec3 pos;
    Vec3 vel;
    float radius = 0.25f;
    float life = 0.0f;
    float maxLife = 1.0f;
};

struct CarState {
    // Kinematics (world XZ plane; +X is yaw=0, +Z is right at yaw=0)
    Vec2 pos{0.0f, 0.0f};
    Vec2 vel{0.0f, 0.0f};
    float yaw = 0.0f;
    float yawRate = 0.0f;
    float steerAngle = 0.0f; // Front wheel steering angle (radians)
    float wheelSpin = 0.0f;  // Cumulative visual wheel rotation (radians)

    // Weight transfer & suspension attitude
    float longAccel = 0.0f;      // Local forward acceleration (m/s^2)
    float latAccel = 0.0f;       // Local lateral acceleration (m/s^2)
    float frontLoadFrac = 0.50f; // 0.25..0.75 (0.5 = 50:50 static RX-7 balance)
    float rightLoadFrac = 0.50f; // 0.20..0.80 (lateral load transfer)
    float pitchRad = 0.0f;       // Positive = nose up (squat), negative = nose dive
    float pitchVel = 0.0f;
    float rollRad = 0.0f;        // Body roll angle
    float rollVel = 0.0f;

    // Drivetrain (13B-REW Sequential Twin-Turbo Rotary)
    float rpm = 1050.0f;
    int gear = 1;                // -1 = R, 1..5 = forward gears
    float boost = 0.0f;          // 0..1 turbo boost pressure
    float bovTimer = 0.0f;       // Blow-off valve flutter trigger timer
    float backfireTimer = 0.0f;  // Exhaust flash on lift-off
    float prevThrottle = 0.0f;

    // Telemetry & drift scoring
    float speedMs = 0.0f;
    float speedKmh = 0.0f;
    float slipAngleDeg = 0.0f;   // Chassis drift angle in degrees
    float rearTireSlip = 0.0f;   // 0..1 normalized tire screech/smoke intensity
    bool isDrifting = false;
    bool brakeLightsOn = false;
    bool reversing = false;

    float currentDriftScore = 0.0f;
    float totalScore = 0.0f;
    float bestDriftScore = 0.0f;
    float comboMultiplier = 1.0f;
    float driftGraceTimer = 0.0f;
    bool pillarProximityActive = false;

    // Collision feedback
    float lastImpactSpeed = 0.0f;
    float impactFlashTimer = 0.0f;
    float cameraShake = 0.0f;
};

class Rx7Simulation {
public:
    static constexpr float kHalfLength = 2.14f; // RX-7 FD3S ~4.28m long
    static constexpr float kHalfWidth  = 0.88f; // RX-7 FD3S ~1.76m wide
    static constexpr float kWheelbase  = 2.426f;
    static constexpr float kTrackWidth = 1.46f;
    static constexpr float kCgHeight   = 0.46f;
    static constexpr float kMassKg     = 1280.0f;
    static constexpr float kGravity    = 9.81f;

    Rx7Simulation();

    void Reset(const TokyoGarage& garage);
    void Step(float dt, const ControlInput& input, const TokyoGarage& garage);

    const CarState& State() const { return state_; }
    const std::deque<SkidSegment>& Skids() const { return skids_; }
    const std::vector<SmokePuff>& Smoke() const { return smoke_; }

    // Exposes mutable state only for targeted unit-test setups if needed.
    CarState& MutableStateForTests() { return state_; }

private:
    void UpdateWeightTransfer(float dt);
    void UpdateDrivetrain(float dt, float localVx, const ControlInput& input);
    void UpdateDriftScoring(float dt, const TokyoGarage& garage);
    void UpdateEffects(float dt, float localVx);

    CarState state_;
    std::deque<SkidSegment> skids_;
    std::vector<SmokePuff> smoke_;

    Vec2 prevRearLeft_{0.0f, 0.0f};
    Vec2 prevRearRight_{0.0f, 0.0f};
    bool hasPrevSkidPos_ = false;
    float smokeAccum_ = 0.0f;
    unsigned int rngState_ = 0x9E3779B9u;

    float NextRand01();
};

} // namespace rx7
'''

# -----------------------------------------------------------------------------
# src/car_physics.cpp
# -----------------------------------------------------------------------------
files["src/car_physics.cpp"] = r'''#include "car_physics.hpp"

#include <algorithm>
#include <cmath>

namespace rx7 {

namespace {

// Smooth Pacejka-inspired lateral friction curve:
// Peaks around 11-14 deg slip and drops gradually so drifts remain wide and controllable.
float TireLateralForce(float slipAngleRad, float normalLoadN, float peakMu, float slideMu) {
    const float absSlip = std::fabs(slipAngleRad);
    const float stiffness = 7.4f;
    const float shape = 1.42f;
    const float raw = std::sin(shape * std::atan(stiffness * absSlip));
    const float slideBlend = Clamp((absSlip - 0.24f) / 0.55f, 0.0f, 1.0f);
    const float effectiveMu = Lerp(peakMu, slideMu, slideBlend);
    const float sign = (slipAngleRad >= 0.0f) ? 1.0f : -1.0f;
    return -sign * effectiveMu * normalLoadN * raw;
}

} // namespace

Rx7Simulation::Rx7Simulation() {
    smoke_.reserve(200);
}

float Rx7Simulation::NextRand01() {
    rngState_ ^= rngState_ << 13;
    rngState_ ^= rngState_ >> 17;
    rngState_ ^= rngState_ << 5;
    return static_cast<float>(rngState_ & 0xFFFFu) / 65535.0f;
}

void Rx7Simulation::Reset(const TokyoGarage& garage) {
    state_ = CarState{};
    state_.pos = garage.SpawnPosition();
    state_.yaw = garage.SpawnYaw();
    state_.frontLoadFrac = 0.50f;
    state_.rightLoadFrac = 0.50f;
    state_.rpm = 1050.0f;
    state_.gear = 1;

    skids_.clear();
    smoke_.clear();
    hasPrevSkidPos_ = false;
    smokeAccum_ = 0.0f;
}

void Rx7Simulation::Step(float dt, const ControlInput& input, const TokyoGarage& garage) {
    dt = Clamp(dt, 0.0005f, 0.05f);
    state_.lastImpactSpeed = 0.0f;

    const float c = std::cos(state_.yaw);
    const float s = std::sin(state_.yaw);
    const Vec2 fwd{c, s};
    const Vec2 right{-s, c};

    const float localVx = Dot(state_.vel, fwd);
    const float localVy = Dot(state_.vel, right);
    const float speed = Length(state_.vel);
    const float prevLocalVx = localVx;
    const float prevLocalVy = localVy;

    // 1. Speed-sensitive steering + subtle drift countersteer assist so slides feel crisp on keyboard
    const float maxSteer = 0.64f; // ~36.6 deg lock (drift-spec FD knuckle angle)
    const float speedFactor = 1.0f / (1.0f + speed * 0.022f);
    float desiredSteer = Clamp(input.steer, -1.0f, 1.0f) * maxSteer * Lerp(0.65f, 1.0f, speedFactor);

    // Subtle self-aligning caster torque toward velocity vector when sliding
    if (speed > 4.0f && std::fabs(localVy) > 1.2f && std::fabs(input.steer) < 0.05f) {
        const float velSlip = std::atan2(localVy, std::max(std::fabs(localVx), 2.0f));
        desiredSteer = Clamp(velSlip * 0.45f, -0.42f, 0.42f);
    }

    const float steerRate = (std::fabs(desiredSteer) > std::fabs(state_.steerAngle)) ? 4.4f : 5.8f;
    state_.steerAngle = MoveToward(state_.steerAngle, desiredSteer, steerRate * dt);

    // 2. Normal loads from dynamic weight transfer (50:50 static RX-7 distribution)
    const float totalWeightN = kMassKg * kGravity;
    const float frontLoadN = totalWeightN * state_.frontLoadFrac;
    const float rearLoadN  = totalWeightN * (1.0f - state_.frontLoadFrac);

    // 3. Longitudinal propulsion / braking / reverse
    const float aDist = kWheelbase * 0.50f;
    const float bDist = kWheelbase * 0.50f;

    float driveForce = 0.0f;
    state_.brakeLightsOn = (input.brake > 0.08f) || input.handbrake;
    state_.reversing = false;

    if (input.throttle > 0.02f) {
        // Strong twin-turbo 13B midrange/top-end pull (~280-320 PS tuned FD3S)
        const float powerCurve = Lerp(1.08f, 0.72f, Clamp(speed / 44.0f, 0.0f, 1.0f));
        driveForce += input.throttle * 9200.0f * powerCurve;
    }

    if (input.brake > 0.02f) {
        if (localVx > 0.9f) {
            driveForce -= input.brake * 13500.0f;
        } else {
            // Engage reverse smoothly
            state_.reversing = true;
            driveForce -= input.brake * 4400.0f;
        }
    }

    if (input.handbrake) {
        const float hbSign = (localVx >= 0.0f) ? 1.0f : -1.0f;
        if (std::fabs(localVx) > 0.25f) {
            driveForce -= hbSign * 4200.0f;
        }
    }

    // Aerodynamic drag + rolling resistance
    const float aeroDrag = -0.38f * localVx * std::fabs(localVx);
    const float rollingDrag = -165.0f * (std::fabs(localVx) > 0.05f ? (localVx > 0.0f ? 1.0f : -1.0f) : localVx * 20.0f);
    float totalLongForce = driveForce + aeroDrag + rollingDrag;

    // 4. Axle slip angles & Pacejka lateral tire forces
    float frontLatForce = 0.0f;
    float rearLatForce = 0.0f;
    float yawTorque = 0.0f;

    if (speed > 0.35f || std::fabs(state_.yawRate) > 0.05f) {
        const float vxSafe = std::max(std::fabs(localVx), 1.4f);
        const float dirSign = (localVx >= -0.1f) ? 1.0f : -1.0f;

        const float alphaFront = std::atan2(localVy + state_.yawRate * aDist, vxSafe) - state_.steerAngle * dirSign;
        const float alphaRear  = std::atan2(localVy - state_.yawRate * bDist, vxSafe);

        // Grip coefficients tuned for polished Tokyo concrete garage decks:
        // Front bites eagerly (especially under trail-braking weight transfer);
        // Rear breaks progressively under throttle or handbrake.
        const float frontPeakMu = 1.24f;
        const float frontSlideMu = 1.02f;

        // Throttle breaks rear lateral grip smoothly (traction circle approximation)
        const float throttleOversteer = input.throttle * Clamp(speed / 9.0f, 0.0f, 1.0f) * 0.26f;
        float rearPeakMu  = 1.12f - throttleOversteer;
        float rearSlideMu = 0.84f - throttleOversteer * 0.65f;

        if (input.handbrake) {
            rearPeakMu  = 0.34f;
            rearSlideMu = 0.26f;
        }

        frontLatForce = TireLateralForce(alphaFront, frontLoadN, frontPeakMu, frontSlideMu);
        rearLatForce  = TireLateralForce(alphaRear,  rearLoadN,  rearPeakMu,  rearSlideMu);

        // Front wheel lateral force acts perpendicular to steered wheel
        const float frontLatX = -frontLatForce * std::sin(state_.steerAngle);
        const float frontLatY =  frontLatForce * std::cos(state_.steerAngle);
        totalLongForce += frontLatX;

        // Angular torque around CG + subtle drift-angle yaw damping to prevent sudden snap spins
        const float lateralTotal = frontLatY + rearLatForce;
        const float driftDamping = -1850.0f * state_.yawRate * (1.0f + 0.35f * std::fabs(alphaRear));
        yawTorque = aDist * frontLatY - bDist * rearLatForce + driftDamping;

        // Apply forces in local space
        const float axLocal = totalLongForce / kMassKg;
        const float ayLocal = lateralTotal / kMassKg;

        // Convert to world acceleration (note Coriolis term is naturally handled in world vel)
        const float newLocalVx = localVx + (axLocal + state_.yawRate * localVy) * dt;
        const float newLocalVy = localVy + (ayLocal - state_.yawRate * localVx) * dt;

        state_.vel = fwd * newLocalVx + right * newLocalVy;

        const float inertiaZ = 1850.0f; // kg*m^2 (compact mid-front rotary mass centralization)
        state_.yawRate += (yawTorque / inertiaZ) * dt;
        state_.yawRate = Clamp(state_.yawRate, -3.4f, 3.4f);

        // Normalized rear tire slip intensity for audio screech, skidmarks, and smoke
        const float slipMag = std::fabs(alphaRear) * Clamp(speed / 5.0f, 0.0f, 1.2f);
        const float hbSlip = input.handbrake && speed > 2.0f ? 0.85f : 0.0f;
        const float wheelSpinSlip = (input.throttle > 0.7f && std::fabs(alphaRear) > 0.18f) ? 0.35f : 0.0f;
        state_.rearTireSlip = Clamp((slipMag - 0.14f) * 1.45f + hbSlip + wheelSpinSlip, 0.0f, 1.0f);
    } else {
        // Low-speed static friction settle so the RX-7 comes to a clean stop without creeping
        const float newLocalVx = localVx + (totalLongForce / kMassKg) * dt;
        const float dampedVx = (std::fabs(input.throttle) < 0.02f && std::fabs(input.brake) < 0.02f && std::fabs(newLocalVx) < 0.25f)
            ? 0.0f : newLocalVx;
        state_.vel = fwd * dampedVx + right * (localVy * std::exp(-12.0f * dt));
        state_.yawRate *= std::exp(-14.0f * dt);
        state_.rearTireSlip = 0.0f;
    }

    // 5. Integrate pose
    state_.yaw = WrapAngle(state_.yaw + state_.yawRate * dt);
    state_.pos += state_.vel * dt;

    // 6. Measure local accelerations for weight transfer before collision impulse spikes
    const float nc = std::cos(state_.yaw);
    const float ns = std::sin(state_.yaw);
    const Vec2 newFwd{nc, ns};
    const Vec2 newRight{-ns, nc};
    const float postVx = Dot(state_.vel, newFwd);
    const float postVy = Dot(state_.vel, newRight);

    const float rawAx = Clamp((postVx - prevLocalVx) / dt, -18.0f, 18.0f);
    const float rawAy = Clamp((postVy - prevLocalVy) / dt + state_.yawRate * postVx, -18.0f, 18.0f);
    state_.longAccel = Lerp(state_.longAccel, rawAx, Clamp(dt * 12.0f, 0.0f, 1.0f));
    state_.latAccel  = Lerp(state_.latAccel,  rawAy, Clamp(dt * 12.0f, 0.0f, 1.0f));

    // 7. Garage pillar & perimeter wall collisions
    CollisionResult col = garage.ResolveCarFootprint(state_.pos, state_.yaw, kHalfLength, kHalfWidth);
    if (col.hit) {
        const float vn = Dot(state_.vel, col.normal);
        if (vn < 0.0f) {
            const float impactSpeed = -vn;
            state_.lastImpactSpeed = impactSpeed;

            const float restitution = 0.22f;
            const Vec2 normalVel = col.normal * vn;
            const Vec2 tangentVel = state_.vel - normalVel;
            // Wall-scrape friction preserves glide along concrete walls while bleeding energy
            state_.vel = tangentVel * 0.86f - normalVel * restitution;

            // Off-center impact imparts realistic yaw bump
            const Vec2 arm = col.contactPoint - state_.pos;
            const float cross = arm.x * col.normal.y - arm.y * col.normal.x;
            state_.yawRate += Clamp(cross * impactSpeed * 0.14f, -1.6f, 1.6f);

            if (impactSpeed > 1.8f) {
                state_.cameraShake = Clamp(state_.cameraShake + impactSpeed * 0.035f, 0.0f, 0.45f);
            }
            if (impactSpeed > 4.2f) {
                // Hard wall slam cancels unbanked drift combo
                state_.currentDriftScore = 0.0f;
                state_.comboMultiplier = 1.0f;
                state_.isDrifting = false;
                state_.impactFlashTimer = 0.45f;
            }
        }
    }

    // 8. Derived speed, slip angle, weight transfer springs, rotary RPM, drift score, FX
    state_.speedMs = Length(state_.vel);
    state_.speedKmh = state_.speedMs * 3.6f;

    const float finalVx = Dot(state_.vel, newFwd);
    const float finalVy = Dot(state_.vel, newRight);
    state_.wheelSpin += (finalVx / 0.315f) * dt;

    if (state_.speedMs > 1.5f) {
        state_.slipAngleDeg = std::atan2(finalVy, std::max(std::fabs(finalVx), 0.5f)) * kRadToDeg;
    } else {
        state_.slipAngleDeg = 0.0f;
    }

    UpdateWeightTransfer(dt);
    UpdateDrivetrain(dt, finalVx, input);
    UpdateDriftScoring(dt, garage);
    UpdateEffects(dt, finalVx);

    state_.impactFlashTimer = std::max(0.0f, state_.impactFlashTimer - dt);
    state_.cameraShake = std::max(0.0f, state_.cameraShake - dt * 1.4f);
}

void Rx7Simulation::UpdateWeightTransfer(float dt) {
    // Physical load transfer fractions from CG height, wheelbase, and track width
    const float dFront = Clamp(-(state_.longAccel * kCgHeight) / (kGravity * kWheelbase), -0.24f, 0.24f);
    const float dRight = Clamp((state_.latAccel * kCgHeight) / (kGravity * kTrackWidth), -0.28f, 0.28f);

    state_.frontLoadFrac = Clamp(0.50f + dFront, 0.26f, 0.74f);
    state_.rightLoadFrac = Clamp(0.50f + dRight, 0.22f, 0.78f);

    // Damped second-order spring suspension for expressive RX-7 pitch (squat/dive) & roll
    const float targetPitch = Clamp(state_.longAccel * 0.0052f, -0.065f, 0.055f);
    const float targetRoll  = Clamp(-state_.latAccel * 0.0085f, -0.105f, 0.105f);

    const float omega = 11.5f;
    const float zeta  = 0.72f;

    const float pitchAccel = omega * omega * (targetPitch - state_.pitchRad) - 2.0f * zeta * omega * state_.pitchVel;
    state_.pitchVel += pitchAccel * dt;
    state_.pitchRad += state_.pitchVel * dt;

    const float rollAccel = omega * omega * (targetRoll - state_.rollRad) - 2.0f * zeta * omega * state_.rollVel;
    state_.rollVel += rollAccel * dt;
    state_.rollRad += state_.rollVel * dt;
}

void Rx7Simulation::UpdateDrivetrain(float dt, float localVx, const ControlInput& input) {
    // 5-speed close-ratio RX-7 gearbox + reverse
    static constexpr float kGearSpeeds[6] = {0.0f, 15.0f, 25.0f, 36.0f, 48.0f, 64.0f};
    const float absVx = std::fabs(localVx);

    if (state_.reversing) {
        state_.gear = -1;
    } else {
        if (state_.gear < 1) state_.gear = 1;
        while (state_.gear < 5 && absVx > kGearSpeeds[state_.gear] * 0.92f) {
            ++state_.gear;
        }
        while (state_.gear > 1 && absVx < kGearSpeeds[state_.gear - 1] * 0.72f) {
            --state_.gear;
        }
    }

    const float gearTop = (state_.gear < 1) ? 14.0f : kGearSpeeds[state_.gear];
    const float gearBase = (state_.gear <= 1) ? 0.0f : kGearSpeeds[state_.gear - 1] * 0.55f;
    const float wheelRatio = Clamp((absVx - gearBase) / std::max(gearTop - gearBase, 4.0f), 0.0f, 1.05f);

    // Rotary climbs briskly under wheelspin/drift or clutch-kick
    const float slipRevBoost = state_.rearTireSlip * input.throttle * 1450.0f;
    const float freeRev = (absVx < 1.2f) ? input.throttle * 4800.0f : 0.0f;
    const float targetRpm = Clamp(1050.0f + wheelRatio * 7250.0f + slipRevBoost + freeRev, 1000.0f, 8650.0f);

    const float rpmRate = (targetRpm > state_.rpm) ? 10.0f : 6.5f;
    state_.rpm = Lerp(state_.rpm, targetRpm, Clamp(dt * rpmRate, 0.0f, 1.0f));

    // Sequential twin-turbo boost spool + blow-off valve flutter on lift-off
    const float targetBoost = (input.throttle > 0.25f && state_.rpm > 2800.0f)
        ? Clamp((state_.rpm - 2400.0f) / 4800.0f * input.throttle, 0.0f, 1.0f)
        : 0.0f;

    if (state_.prevThrottle > 0.55f && input.throttle < 0.15f && state_.boost > 0.45f) {
        state_.bovTimer = 0.42f;
        state_.backfireTimer = 0.18f;
    }

    state_.boost = Lerp(state_.boost, targetBoost, Clamp(dt * (targetBoost > state_.boost ? 4.2f : 9.0f), 0.0f, 1.0f));
    state_.bovTimer = std::max(0.0f, state_.bovTimer - dt);
    state_.backfireTimer = std::max(0.0f, state_.backfireTimer - dt);
    state_.prevThrottle = input.throttle;
}

void Rx7Simulation::UpdateDriftScoring(float dt, const TokyoGarage& garage) {
    const float absSlip = std::fabs(state_.slipAngleDeg);
    const bool validDrift = (state_.speedMs > 5.0f && absSlip >= 11.0f && absSlip <= 78.0f && !state_.reversing);

    const float pillarDist = garage.NearestPillarClearance(state_.pos, 1.15f);
    state_.pillarProximityActive = validDrift && (pillarDist < 2.6f);

    if (validDrift) {
        state_.isDrifting = true;
        state_.driftGraceTimer = 0.75f;
        const float angleFactor = Clamp((absSlip - 8.0f) / 38.0f, 0.2f, 1.8f);
        const float speedFactor = Clamp(state_.speedKmh / 48.0f, 0.4f, 2.2f);
        const float proximityBonus = state_.pillarProximityActive ? 1.65f : 1.0f;

        state_.comboMultiplier = Clamp(state_.comboMultiplier + dt * 0.28f * proximityBonus, 1.0f, 5.0f);
        state_.currentDriftScore += dt * 160.0f * angleFactor * speedFactor * state_.comboMultiplier * proximityBonus;
    } else if (state_.isDrifting) {
        state_.driftGraceTimer -= dt;
        if (state_.driftGraceTimer <= 0.0f) {
            state_.totalScore += state_.currentDriftScore;
            if (state_.currentDriftScore > state_.bestDriftScore) {
                state_.bestDriftScore = state_.currentDriftScore;
            }
            state_.currentDriftScore = 0.0f;
            state_.comboMultiplier = 1.0f;
            state_.isDrifting = false;
        }
    }
}

void Rx7Simulation::UpdateEffects(float dt, float /*localVx*/) {
    const float c = std::cos(state_.yaw);
    const float s = std::sin(state_.yaw);
    const Vec2 fwd{c, s};
    const Vec2 right{-s, c};

    const Vec2 rearCenter = state_.pos - fwd * (kWheelbase * 0.50f);
    const Vec2 rearLeft  = rearCenter - right * (kTrackWidth * 0.50f);
    const Vec2 rearRight = rearCenter + right * (kTrackWidth * 0.50f);

    if (state_.rearTireSlip > 0.16f && state_.speedMs > 2.2f) {
        if (hasPrevSkidPos_) {
            const float distSq = LengthSq(rearLeft - prevRearLeft_);
            if (distSq > 0.06f && distSq < 6.0f) {
                const float alpha = Clamp(state_.rearTireSlip * 0.85f, 0.15f, 0.85f);
                skids_.push_back({prevRearLeft_, rearLeft, alpha});
                skids_.push_back({prevRearRight_, rearRight, alpha});
                while (skids_.size() > 640) {
                    skids_.pop_front();
                }
                prevRearLeft_ = rearLeft;
                prevRearRight_ = rearRight;
            }
        } else {
            prevRearLeft_ = rearLeft;
            prevRearRight_ = rearRight;
            hasPrevSkidPos_ = true;
        }

        // Spawn tire smoke puffs
        smokeAccum_ += dt * (18.0f + 34.0f * state_.rearTireSlip);
        while (smokeAccum_ >= 1.0f) {
            smokeAccum_ -= 1.0f;
            const Vec2& wheelPos = (NextRand01() > 0.5f) ? rearLeft : rearRight;
            SmokePuff p;
            p.pos = {wheelPos.x, 0.18f, wheelPos.y};
            p.vel = {
                state_.vel.x * 0.18f + (NextRand01() - 0.5f) * 1.1f,
                0.75f + NextRand01() * 0.85f,
                state_.vel.y * 0.18f + (NextRand01() - 0.5f) * 1.1f
            };
            p.radius = 0.24f + NextRand01() * 0.14f;
            p.maxLife = 0.75f + NextRand01() * 0.45f;
            p.life = p.maxLife;
            if (smoke_.size() < 180) {
                smoke_.push_back(p);
            }
        }
    } else {
        hasPrevSkidPos_ = false;
    }

    // Update active smoke puffs
    for (std::size_t i = 0; i < smoke_.size(); ) {
        SmokePuff& p = smoke_[i];
        p.life -= dt;
        if (p.life <= 0.0f) {
            smoke_[i] = smoke_.back();
            smoke_.pop_back();
        } else {
            p.pos = p.pos + p.vel * dt;
            p.vel = p.vel * std::exp(-2.2f * dt);
            p.radius += dt * 0.65f;
            ++i;
        }
    }
}

} // namespace rx7
'''

# -----------------------------------------------------------------------------
# src/audio_synth.hpp
# -----------------------------------------------------------------------------
files["src/audio_synth.hpp"] = r'''#pragma once

#include <atomic>
#include <cstdint>

namespace rx7 {

struct AudioTelemetry {
    float rpm = 1050.0f;
    float throttle = 0.0f;
    float boost = 0.0f;
    float bovTimer = 0.0f;
    float tireSlip = 0.0f;
    float speedKmh = 0.0f;
    float impactSpeed = 0.0f;
};

// Lock-free procedural audio engine for 13B-REW rotary engine, turbo spool/BOV,
// filtered tire screech, collision thud, and click-free mute ramping.
class AudioSynth {
public:
    explicit AudioSynth(float sampleRate = 44100.0f);

    // Called from main simulation thread
    void PushTelemetry(const AudioTelemetry& t);
    void SetMuted(bool muted);
    bool IsMuted() const { return muted_.load(std::memory_order_relaxed); }
    void ToggleMute();

    // Called from real-time audio callback thread (fills 32-bit float mono PCM)
    void RenderMonoFloat(float* outBuffer, unsigned int frames);

private:
    float sampleRate_ = 44100.0f;

    // Atomic telemetry inputs (main thread -> audio thread)
    std::atomic<float> rpm_{1050.0f};
    std::atomic<float> throttle_{0.0f};
    std::atomic<float> boost_{0.0f};
    std::atomic<float> bovTimer_{0.0f};
    std::atomic<float> tireSlip_{0.0f};
    std::atomic<float> speedKmh_{0.0f};
    std::atomic<float> pendingImpact_{0.0f};
    std::atomic<bool>  muted_{false};

    // Audio-thread DSP state
    float masterGain_ = 1.0f;
    float smoothRpm_ = 1050.0f;
    float smoothThrottle_ = 0.0f;
    float smoothSlip_ = 0.0f;

    float rotaryPhase_ = 0.0f;
    float brapPhase_ = 0.0f;
    float turboPhase_ = 0.0f;
    float bovPhase_ = 0.0f;

    // Collision thud envelope
    float thudEnv_ = 0.0f;
    float thudPhase_ = 0.0f;

    // Dual state-variable bandpass filters for realistic concrete tire screech
    float bp1Low_ = 0.0f, bp1Band_ = 0.0f;
    float bp2Low_ = 0.0f, bp2Band_ = 0.0f;

    // Exhaust warmth low-pass
    float engLp_ = 0.0f;

    // Fast audio-thread noise generator
    uint32_t noiseState_ = 0x12345678u;
    float NextNoise();
};

} // namespace rx7
'''

# -----------------------------------------------------------------------------
# src/audio_synth.cpp
# -----------------------------------------------------------------------------
files["src/audio_synth.cpp"] = r'''#include "audio_synth.hpp"
#include "math_types.hpp"

#include <cmath>

namespace rx7 {

AudioSynth::AudioSynth(float sampleRate)
    : sampleRate_(sampleRate > 8000.0f ? sampleRate : 44100.0f) {}

void AudioSynth::PushTelemetry(const AudioTelemetry& t) {
    rpm_.store(Clamp(t.rpm, 800.0f, 9200.0f), std::memory_order_relaxed);
    throttle_.store(Clamp(t.throttle, 0.0f, 1.0f), std::memory_order_relaxed);
    boost_.store(Clamp(t.boost, 0.0f, 1.0f), std::memory_order_relaxed);
    bovTimer_.store(Clamp(t.bovTimer, 0.0f, 1.0f), std::memory_order_relaxed);
    tireSlip_.store(Clamp(t.tireSlip, 0.0f, 1.0f), std::memory_order_relaxed);
    speedKmh_.store(Clamp(t.speedKmh, 0.0f, 220.0f), std::memory_order_relaxed);

    if (t.impactSpeed > 1.2f) {
        float prev = pendingImpact_.load(std::memory_order_relaxed);
        if (t.impactSpeed > prev) {
            pendingImpact_.store(t.impactSpeed, std::memory_order_relaxed);
        }
    }
}

void AudioSynth::SetMuted(bool muted) {
    muted_.store(muted, std::memory_order_relaxed);
}

void AudioSynth::ToggleMute() {
    bool cur = muted_.load(std::memory_order_relaxed);
    muted_.store(!cur, std::memory_order_relaxed);
}

float AudioSynth::NextNoise() {
    noiseState_ ^= noiseState_ << 13;
    noiseState_ ^= noiseState_ >> 17;
    noiseState_ ^= noiseState_ << 5;
    return (static_cast<float>(noiseState_ & 0xFFFFu) / 32767.5f) - 1.0f;
}

void AudioSynth::RenderMonoFloat(float* outBuffer, unsigned int frames) {
    if (!outBuffer || frames == 0) return;

    const float targetRpm      = rpm_.load(std::memory_order_relaxed);
    const float targetThrottle = throttle_.load(std::memory_order_relaxed);
    const float boostVal       = boost_.load(std::memory_order_relaxed);
    const float bovVal         = bovTimer_.load(std::memory_order_relaxed);
    const float targetSlip     = tireSlip_.load(std::memory_order_relaxed);
    const float speedVal       = speedKmh_.load(std::memory_order_relaxed);
    const bool  isMuted        = muted_.load(std::memory_order_relaxed);

    const float hit = pendingImpact_.exchange(0.0f, std::memory_order_relaxed);
    if (hit > 1.2f) {
        thudEnv_ = Clamp(hit / 12.0f, 0.25f, 1.0f);
        thudPhase_ = 0.0f;
    }

    const float invSr = 1.0f / sampleRate_;
    const float muteTarget = isMuted ? 0.0f : 1.0f;
    const float muteStep = 1.0f / (0.012f * sampleRate_); // 12 ms smooth fade

    for (unsigned int i = 0; i < frames; ++i) {
        // Click-free master mute ramp
        masterGain_ = MoveToward(masterGain_, muteTarget, muteStep);

        // Smooth control parameters per-sample to eliminate zipper noise
        smoothRpm_      += (targetRpm - smoothRpm_) * 0.0025f;
        smoothThrottle_ += (targetThrottle - smoothThrottle_) * 0.003f;
        smoothSlip_     += (targetSlip - smoothSlip_) * 0.004f;

        // ---------------------------------------------------------------------
        // 1. 13B-REW Twin-Rotor Wankel Engine
        //    2 rotors fire 2 combustion impulses per eccentric shaft rev,
        //    with pronounced 2nd, 3rd, and 5th triangular-wave harmonics.
        // ---------------------------------------------------------------------
        const float firingHz = (smoothRpm_ / 60.0f) * 2.0f;
        rotaryPhase_ += firingHz * invSr;
        if (rotaryPhase_ >= 1.0f) rotaryPhase_ -= 1.0f;

        // Subtle ported-rotary idle lope ("brap-brap") below 2200 RPM
        brapPhase_ += (firingHz * 0.22f) * invSr;
        if (brapPhase_ >= 1.0f) brapPhase_ -= 1.0f;
        const float idleFactor = Clamp((2200.0f - smoothRpm_) / 1200.0f, 0.0f, 1.0f);
        const float brapMod = 1.0f - idleFactor * 0.36f * (0.5f + 0.5f * std::sin(kTwoPi * brapPhase_));

        const float p = kTwoPi * rotaryPhase_;
        const float h1 = std::sin(p);
        const float h2 = std::sin(2.0f * p + 0.3f) * 0.65f;
        const float h3 = std::sin(3.0f * p + 0.7f) * (0.48f + 0.25f * smoothThrottle_);
        const float h5 = std::sin(5.0f * p) * (0.22f + 0.28f * Clamp((smoothRpm_ - 3500.0f) / 5000.0f, 0.0f, 1.0f));
        const float sawBite = (2.0f * rotaryPhase_ - 1.0f) * (0.18f + 0.22f * smoothThrottle_);

        float rawEngine = (h1 + h2 + h3 + h5 + sawBite) * 0.34f * brapMod;
        // Soft saturation for warm rotary exhaust rasp
        rawEngine = std::tanh(rawEngine * (1.2f + 1.1f * smoothThrottle_));
        const float lpAlpha = Clamp(0.14f + (smoothRpm_ / 9000.0f) * 0.45f + smoothThrottle_ * 0.2f, 0.1f, 0.85f);
        engLp_ += lpAlpha * (rawEngine - engLp_);
        const float engineGain = 0.22f + 0.20f * smoothThrottle_ + 0.10f * Clamp(smoothRpm_ / 8500.0f, 0.0f, 1.0f);
        float sample = engLp_ * engineGain;

        // ---------------------------------------------------------------------
        // 2. Twin-Turbo Spool Whine + Lift-Off Blow-Off Valve Flutter
        // ---------------------------------------------------------------------
        const float turboHz = 1650.0f + boostVal * 2700.0f;
        turboPhase_ += turboHz * invSr;
        if (turboPhase_ >= 1.0f) turboPhase_ -= 1.0f;
        sample += std::sin(kTwoPi * turboPhase_) * boostVal * 0.035f;

        if (bovVal > 0.01f) {
            bovPhase_ += 24.0f * invSr; // Rapid compressor surge flutter ("stu-tu-tu")
            if (bovPhase_ >= 1.0f) bovPhase_ -= 1.0f;
            const float pulse = std::max(0.0f, std::sin(kTwoPi * bovPhase_));
            sample += NextNoise() * pulse * bovVal * 0.11f;
        }

        // ---------------------------------------------------------------------
        // 3. Tire Screech on Garage Concrete (Dual Resonant Bandpass Noise)
        // ---------------------------------------------------------------------
        if (smoothSlip_ > 0.02f) {
            const float n = NextNoise();
            const float f1 = Clamp((820.0f + speedVal * 4.2f + smoothSlip_ * 160.0f) * invSr * kTwoPi, 0.05f, 0.9f);
            const float f2 = Clamp((1680.0f + speedVal * 6.5f) * invSr * kTwoPi, 0.08f, 1.1f);
            const float q1 = 0.14f;
            const float q2 = 0.18f;

            bp1Low_ += f1 * bp1Band_;
            float hp1 = n - bp1Low_ - q1 * bp1Band_;
            bp1Band_ += f1 * hp1;

            bp2Low_ += f2 * bp2Band_;
            float hp2 = n - bp2Low_ - q2 * bp2Band_;
            bp2Band_ += f2 * hp2;

            const float screech = std::tanh((bp1Band_ * 0.65f + bp2Band_ * 0.45f) * 1.4f);
            sample += screech * smoothSlip_ * 0.24f;
        }

        // ---------------------------------------------------------------------
        // 4. Concrete Wall / Pillar Impact Thud
        // ---------------------------------------------------------------------
        if (thudEnv_ > 0.001f) {
            const float thudHz = 42.0f + 78.0f * thudEnv_;
            thudPhase_ += thudHz * invSr;
            if (thudPhase_ >= 1.0f) thudPhase_ -= 1.0f;
            const float thud = (std::sin(kTwoPi * thudPhase_) * 0.78f + NextNoise() * 0.22f) * thudEnv_;
            sample += thud * 0.45f;
            thudEnv_ *= std::exp(-16.0f * invSr);
        }

        outBuffer[i] = Clamp(sample * masterGain_, -0.95f, 0.95f);
    }
}

} // namespace rx7
'''

# -----------------------------------------------------------------------------
# src/hud_layout.hpp
# -----------------------------------------------------------------------------
files["src/hud_layout.hpp"] = r'''#pragma once

namespace rx7 {

struct RectF {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;

    float Right() const { return x + w; }
    float Bottom() const { return y + h; }

    bool Contains(float px, float py) const {
        return px >= x && px <= Right() && py >= y && py <= Bottom();
    }

    bool Overlaps(const RectF& other) const {
        return x < other.Right() && Right() > other.x &&
               y < other.Bottom() && Bottom() > other.y;
    }
};

struct HudLayout {
    float scale = 1.0f;
    bool narrowMode = false;
    bool compactMode = false;
    bool showControlsPanel = true;
    bool showWeightBall = true;

    RectF scorePanel;
    RectF muteButton;
    RectF telemetryPanel;
    RectF controlsPanel;
    RectF driftBanner;

    int fontTitle = 22;
    int fontBody = 16;
    int fontSmall = 13;
};

// Computes guaranteed non-overlapping, viewport-clamped HUD bounds for any window size >= 420x320.
HudLayout ComputeHudLayout(int screenW, int screenH);

} // namespace rx7
'''

# -----------------------------------------------------------------------------
# src/hud_layout.cpp
# -----------------------------------------------------------------------------
files["src/hud_layout.cpp"] = r'''#include "hud_layout.hpp"
#include "math_types.hpp"

#include <algorithm>
#include <cmath>

namespace rx7 {

HudLayout ComputeHudLayout(int screenW, int screenH) {
    const float w = static_cast<float>(std::max(screenW, 320));
    const float h = static_cast<float>(std::max(screenH, 240));

    HudLayout layout;
    layout.scale = Clamp(std::min(w / 1280.0f, h / 720.0f), 0.52f, 1.30f);
    layout.narrowMode = (w < 640.0f);
    layout.compactMode = (!layout.narrowMode && w < 900.0f);

    const float pad = std::round(Clamp(14.0f * layout.scale, 8.0f, 20.0f));
    const float gap = std::round(Clamp(10.0f * layout.scale, 6.0f, 14.0f));

    layout.fontTitle = std::max(14, static_cast<int>(std::round(24.0f * layout.scale)));
    layout.fontBody  = std::max(11, static_cast<int>(std::round(16.0f * layout.scale)));
    layout.fontSmall = std::max(10, static_cast<int>(std::round(13.0f * layout.scale)));

    // -------------------------------------------------------------------------
    // Top Row: Score panel (left) + Clickable Mute pill (right)
    // -------------------------------------------------------------------------
    const float muteW = std::round(Clamp(156.0f * layout.scale, 108.0f, 200.0f));
    const float muteH = std::round(Clamp(38.0f * layout.scale, 28.0f, 48.0f));
    layout.muteButton = {w - pad - muteW, pad, muteW, muteH};

    const float maxScoreW = std::max(140.0f, layout.muteButton.x - pad - gap);
    const float desiredScoreW = std::round(Clamp(275.0f * layout.scale, 165.0f, 340.0f));
    const float scoreW = std::min(desiredScoreW, maxScoreW);
    const float scoreH = std::round(Clamp((layout.narrowMode ? 76.0f : 92.0f) * layout.scale, 62.0f, 118.0f));
    layout.scorePanel = {pad, pad, scoreW, scoreH};

    // -------------------------------------------------------------------------
    // Bottom Row: Telemetry (right) + Controls Legend (left or compact strip)
    // -------------------------------------------------------------------------
    const float teleH = std::round(Clamp((layout.narrowMode ? 96.0f : 122.0f) * layout.scale, 76.0f, 152.0f));
    const float desiredTeleW = std::round(Clamp((layout.narrowMode ? 245.0f : 315.0f) * layout.scale, 190.0f, 390.0f));
    const float teleW = std::min(desiredTeleW, w - 2.0f * pad);
    layout.telemetryPanel = {w - pad - teleW, h - pad - teleH, teleW, teleH};

    layout.showWeightBall = (teleW >= 225.0f && teleH >= 86.0f);

    const float availLeftW = layout.telemetryPanel.x - pad - gap;
    const float availVertGap = layout.telemetryPanel.y - layout.scorePanel.Bottom() - 2.0f * gap;

    if (availLeftW >= 185.0f) {
        // Wide or medium window: place controls cleanly at bottom-left
        const float ctrlW = std::min(std::round(Clamp(320.0f * layout.scale, 185.0f, 380.0f)), availLeftW);
        const float ctrlH = std::min(std::round(Clamp(88.0f * layout.scale, 60.0f, 110.0f)), teleH);
        layout.controlsPanel = {pad, h - pad - ctrlH, ctrlW, ctrlH};
        layout.showControlsPanel = true;
    } else if (availVertGap >= 46.0f) {
        // Narrow window: place a compact one-line control strip directly above bottom telemetry
        const float ctrlH = std::round(Clamp(30.0f * layout.scale, 24.0f, 34.0f));
        const float ctrlW = w - 2.0f * pad;
        layout.controlsPanel = {pad, layout.telemetryPanel.y - gap - ctrlH, ctrlW, ctrlH};
        layout.showControlsPanel = true;
    } else {
        // Ultra-short + narrow window (e.g. 420x320): keep screen clean without overlap
        layout.controlsPanel = {0.0f, 0.0f, 0.0f, 0.0f};
        layout.showControlsPanel = false;
    }

    // -------------------------------------------------------------------------
    // Center-top live drift banner (sits strictly below top row, above bottom row)
    // -------------------------------------------------------------------------
    const float topClear = std::max(layout.scorePanel.Bottom(), layout.muteButton.Bottom()) + gap;
    const float bottomClear = (layout.showControlsPanel && layout.controlsPanel.y < layout.telemetryPanel.y)
        ? layout.controlsPanel.y - gap
        : layout.telemetryPanel.y - gap;
    const float bannerW = std::min(std::round(Clamp(270.0f * layout.scale, 170.0f, 330.0f)), w - 2.0f * pad);
    const float bannerH = std::round(Clamp(44.0f * layout.scale, 30.0f, 54.0f));
    const float bannerY = topClear;
    if (bannerY + bannerH <= bottomClear) {
        layout.driftBanner = {(w - bannerW) * 0.5f, bannerY, bannerW, bannerH};
    } else {
        layout.driftBanner = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    return layout;
}

} // namespace rx7
'''

# -----------------------------------------------------------------------------
# src/renderer.hpp
# -----------------------------------------------------------------------------
files["src/renderer.hpp"] = r'''#pragma once

#include "car_physics.hpp"
#include "garage.hpp"
#include "hud_layout.hpp"

#include "raylib.h"

namespace rx7 {

enum class CameraMode {
    Chase = 0,
    LowDrift = 1,
    Hood = 2
};

class GameRenderer {
public:
    GameRenderer();

    void ResetCamera(const CarState& car);
    void CycleCameraMode();
    CameraMode CurrentCameraMode() const { return camMode_; }

    void UpdateCamera(float dt, const CarState& car, const TokyoGarage& garage);
    void DrawWorld(const Rx7Simulation& sim, const TokyoGarage& garage);
    void DrawHud(const Rx7Simulation& sim, const HudLayout& layout, bool isMuted);

private:
    void DrawGarageEnvironment(const TokyoGarage& garage);
    void DrawRx7Model(const CarState& car);
    void DrawSkidsAndSmoke(const Rx7Simulation& sim);

    Camera3D camera_{};
    CameraMode camMode_ = CameraMode::Chase;
    float smoothCamYaw_ = 0.0f;
    Vector3 smoothCamPos_{0.0f, 2.5f, 0.0f};
    Vector3 smoothCamTarget_{0.0f, 0.8f, 0.0f};
};

} // namespace rx7
'''

# -----------------------------------------------------------------------------
# src/renderer.cpp
# -----------------------------------------------------------------------------
files["src/renderer.cpp"] = r'''#include "renderer.hpp"

#include "rlgl.h"
#include <cmath>
#include <cstdio>

namespace rx7 {

namespace {

Color WithAlpha(Color c, unsigned char a) {
    return Color{c.r, c.g, c.b, a};
}

void DrawWheelAssembly(float x, float y, float z, float steerDeg, float spinDeg, bool isFront) {
    rlPushMatrix();
    rlTranslatef(x, y, z);
    if (isFront) {
        rlRotatef(steerDeg, 0.0f, 1.0f, 0.0f);
    }
    rlRotatef(spinDeg, 0.0f, 0.0f, 1.0f);

    // Tire carcass (rotated so cylinder axis aligns with local Z track axle)
    rlPushMatrix();
    rlRotatef(90.0f, 1.0f, 0.0f, 0.0f);
    DrawCylinder(Vector3{0.0f, -0.14f, 0.0f}, 0.315f, 0.315f, 0.28f, 16, Color{24, 25, 29, 255});
    // Bronze 5-spoke JDM alloy rim hub
    DrawCylinder(Vector3{0.0f, -0.148f, 0.0f}, 0.21f, 0.21f, 0.296f, 12, Color{192, 152, 82, 255});
    rlPopMatrix();

    // Brake caliper accent visible inside spoke motion
    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 0.36f, 0.055f, 0.305f, Color{42, 44, 52, 255});
    rlPopMatrix();
}

} // namespace

GameRenderer::GameRenderer() {
    camera_.up = Vector3{0.0f, 1.0f, 0.0f};
    camera_.fovy = 56.0f;
    camera_.projection = CAMERA_PERSPECTIVE;
}

void GameRenderer::CycleCameraMode() {
    int next = (static_cast<int>(camMode_) + 1) % 3;
    camMode_ = static_cast<CameraMode>(next);
}

void GameRenderer::ResetCamera(const CarState& car) {
    smoothCamYaw_ = car.yaw;
    const float c = std::cos(car.yaw);
    const float s = std::sin(car.yaw);
    smoothCamPos_ = Vector3{car.pos.x - c * 7.2f, 2.35f, car.pos.y - s * 7.2f};
    smoothCamTarget_ = Vector3{car.pos.x + c * 2.5f, 0.85f, car.pos.y + s * 2.5f};
    camera_.position = smoothCamPos_;
    camera_.target = smoothCamTarget_;
}

void GameRenderer::UpdateCamera(float dt, const CarState& car, const TokyoGarage& garage) {
    dt = Clamp(dt, 0.0005f, 0.05f);

    // Blend camera heading slightly toward velocity direction while drifting so
    // the player sees the exit apex and upcoming pillars clearly.
    float targetYaw = car.yaw;
    if (car.speedMs > 4.5f && !car.reversing) {
        const float velYaw = std::atan2(car.vel.y, car.vel.x);
        const float diff = WrapAngle(velYaw - car.yaw);
        targetYaw = WrapAngle(car.yaw + diff * 0.45f);
    }

    const float yawDiff = WrapAngle(targetYaw - smoothCamYaw_);
    smoothCamYaw_ = WrapAngle(smoothCamYaw_ + yawDiff * Clamp(dt * 6.5f, 0.0f, 1.0f));

    const float c = std::cos(smoothCamYaw_);
    const float s = std::sin(smoothCamYaw_);
    const float carC = std::cos(car.yaw);
    const float carS = std::sin(car.yaw);

    Vector3 desiredPos{};
    Vector3 desiredTarget{};

    if (camMode_ == CameraMode::Chase) {
        const float dist = 6.9f + Clamp(car.speedKmh / 140.0f, 0.0f, 1.1f);
        desiredPos = Vector3{car.pos.x - c * dist, 2.25f, car.pos.y - s * dist};
        desiredTarget = Vector3{car.pos.x + c * 3.2f, 0.88f, car.pos.y + s * 3.2f};
        camera_.fovy = Lerp(camera_.fovy, 55.0f + Clamp(car.speedKmh * 0.08f, 0.0f, 11.0f), Clamp(dt * 6.0f, 0.0f, 1.0f));
    } else if (camMode_ == CameraMode::LowDrift) {
        const float dist = 5.4f;
        desiredPos = Vector3{car.pos.x - c * dist, 1.38f, car.pos.y - s * dist};
        desiredTarget = Vector3{car.pos.x + c * 4.0f, 0.72f, car.pos.y + s * 4.0f};
        camera_.fovy = Lerp(camera_.fovy, 62.0f, Clamp(dt * 6.0f, 0.0f, 1.0f));
    } else {
        // Hood camera
        desiredPos = Vector3{car.pos.x + carC * 0.55f, 1.18f, car.pos.y + carS * 0.55f};
        desiredTarget = Vector3{car.pos.x + carC * 12.0f, 0.92f, car.pos.y + carS * 12.0f};
        camera_.fovy = Lerp(camera_.fovy, 64.0f, Clamp(dt * 8.0f, 0.0f, 1.0f));
    }

    // Clamp camera strictly inside garage bounds & below ceiling beams so it never clips
    const float margin = 0.85f;
    desiredPos.x = Clamp(desiredPos.x, -garage.HalfWidth() + margin, garage.HalfWidth() - margin);
    desiredPos.z = Clamp(desiredPos.z, -garage.HalfLength() + margin, garage.HalfLength() - margin);
    desiredPos.y = Clamp(desiredPos.y, 0.55f, GarageLayers::kCeilingY - 0.65f);

    const float posSmooth = (camMode_ == CameraMode::Hood) ? 28.0f : 10.5f;
    const float t = Clamp(dt * posSmooth, 0.0f, 1.0f);
    smoothCamPos_.x = Lerp(smoothCamPos_.x, desiredPos.x, t);
    smoothCamPos_.y = Lerp(smoothCamPos_.y, desiredPos.y, t);
    smoothCamPos_.z = Lerp(smoothCamPos_.z, desiredPos.z, t);

    smoothCamTarget_.x = Lerp(smoothCamTarget_.x, desiredTarget.x, t);
    smoothCamTarget_.y = Lerp(smoothCamTarget_.y, desiredTarget.y, t);
    smoothCamTarget_.z = Lerp(smoothCamTarget_.z, desiredTarget.z, t);

    // Subtle impact shake
    float shakeX = 0.0f;
    float shakeY = 0.0f;
    if (car.cameraShake > 0.005f) {
        const float timeNow = static_cast<float>(GetTime());
        shakeX = std::sin(timeNow * 68.0f) * car.cameraShake;
        shakeY = std::cos(timeNow * 83.0f) * car.cameraShake * 0.7f;
    }

    camera_.position = Vector3{smoothCamPos_.x + shakeX, smoothCamPos_.y + shakeY, smoothCamPos_.z};
    camera_.target = smoothCamTarget_;
}

void GameRenderer::DrawWorld(const Rx7Simulation& sim, const TokyoGarage& garage) {
    // Tighten near/far depth clip planes before 3D mode to eliminate distant z-fighting
    rlSetClipPlanes(GarageLayers::kClipNear, GarageLayers::kClipFar);

    ClearBackground(Color{11, 14, 24, 255}); // Midnight Tokyo skyline backdrop

    BeginMode3D(camera_);
    DrawGarageEnvironment(garage);
    DrawSkidsAndSmoke(sim);
    DrawRx7Model(sim.State());
    EndMode3D();
}

void GameRenderer::DrawGarageEnvironment(const TokyoGarage& garage) {
    const float w = garage.HalfWidth() * 2.0f;
    const float l = garage.HalfLength() * 2.0f;

    // 1. Concrete deck floor (strictly at kFloorY = 0.000)
    DrawPlane(Vector3{0.0f, GarageLayers::kFloorY, 0.0f}, Vector2{w, l}, Color{45, 48, 54, 255});

    // Subtle expansion-joint concrete grid raised strictly below markings (0.006)
    const Color jointCol{37, 40, 46, 255};
    for (float x = -garage.HalfWidth() + 4.0f; x < garage.HalfWidth(); x += 8.0f) {
        DrawLine3D(Vector3{x, 0.006f, -garage.HalfLength()}, Vector3{x, 0.006f, garage.HalfLength()}, jointCol);
    }
    for (float z = -garage.HalfLength() + 4.0f; z < garage.HalfLength(); z += 8.0f) {
        DrawLine3D(Vector3{-garage.HalfWidth(), 0.006f, z}, Vector3{garage.HalfWidth(), 0.006f, z}, jointCol);
    }

    // 2. Painted Japanese parking markings & drift lanes (strictly at kMarkingY = 0.014)
    for (const ParkingMarking& m : garage.Markings()) {
        const Color col = m.isAccentYellow ? Color{226, 178, 44, 255} : Color{186, 192, 202, 255};
        DrawCube(Vector3{m.center.x, GarageLayers::kMarkingY, m.center.y}, m.size.x, 0.006f, m.size.y, col);
    }

    // 3. Perimeter concrete parapets with open night-sky gaps & non-coplanar safety stripes
    const float hw = garage.HalfWidth();
    const float hl = garage.HalfLength();
    const float wh = GarageLayers::kWallHeight;
    const float wallThick = 0.65f;
    const Color wallCol{64, 68, 76, 255};
    const Color wallTopCol{84, 88, 96, 255};

    // North & South parapets
    DrawCube(Vector3{0.0f, wh * 0.5f, -hl - wallThick * 0.5f}, w + wallThick * 2.0f, wh, wallThick, wallCol);
    DrawCube(Vector3{0.0f, wh * 0.5f,  hl + wallThick * 0.5f}, w + wallThick * 2.0f, wh, wallThick, wallCol);
    // East & West parapets
    DrawCube(Vector3{-hw - wallThick * 0.5f, wh * 0.5f, 0.0f}, wallThick, wh, l, wallCol);
    DrawCube(Vector3{ hw + wallThick * 0.5f, wh * 0.5f, 0.0f}, wallThick, wh, l, wallCol);

    // Top parapet coping ledges (offset above wall height)
    DrawCube(Vector3{0.0f, wh + 0.05f, -hl - wallThick * 0.5f}, w + wallThick * 2.0f, 0.10f, wallThick + 0.08f, wallTopCol);
    DrawCube(Vector3{0.0f, wh + 0.05f,  hl + wallThick * 0.5f}, w + wallThick * 2.0f, 0.10f, wallThick + 0.08f, wallTopCol);
    DrawCube(Vector3{-hw - wallThick * 0.5f, wh + 0.05f, 0.0f}, wallThick + 0.08f, 0.10f, l, wallTopCol);
    DrawCube(Vector3{ hw + wallThick * 0.5f, wh + 0.05f, 0.0f}, wallThick + 0.08f, 0.10f, l, wallTopCol);

    // Non-coplanar red/white Japanese bumper stripes inset inward by kStripeOutset
    const float so = GarageLayers::kStripeOutset;
    for (float x = -hw + 2.0f; x < hw - 1.5f; x += 4.0f) {
        const Color stripe = (static_cast<int>(std::floor((x + 100.0f) / 4.0f)) % 2 == 0)
            ? Color{208, 48, 56, 255} : Color{225, 228, 232, 255};
        DrawCube(Vector3{x, 0.55f, -hl + so}, 3.6f, 0.22f, 0.02f, stripe);
        DrawCube(Vector3{x, 0.55f,  hl - so}, 3.6f, 0.22f, 0.02f, stripe);
    }
    for (float z = -hl + 2.0f; z < hl - 1.5f; z += 4.0f) {
        const Color stripe = (static_cast<int>(std::floor((z + 100.0f) / 4.0f)) % 2 == 0)
            ? Color{208, 48, 56, 255} : Color{225, 228, 232, 255};
        DrawCube(Vector3{-hw + so, 0.55f, z}, 0.02f, 0.22f, 3.6f, stripe);
        DrawCube(Vector3{ hw - so, 0.55f, z}, 0.02f, 0.22f, 3.6f, stripe);
    }

    // Distant Tokyo skyline neon towers visible above the open parking deck parapet
    const struct Tower { float x, z, w, h; Color c; } towers[] = {
        {-65.0f, -58.0f, 10.0f, 38.0f, Color{24, 30, 52, 255}},
        {-32.0f, -64.0f, 14.0f, 52.0f, Color{28, 26, 48, 255}},
        {  8.0f, -62.0f, 12.0f, 44.0f, Color{20, 34, 54, 255}},
        { 46.0f, -60.0f, 15.0f, 58.0f, Color{30, 24, 46, 255}},
        { 72.0f,  -8.0f, 12.0f, 48.0f, Color{22, 30, 50, 255}},
        { 74.0f,  26.0f, 11.0f, 36.0f, Color{26, 26, 44, 255}},
        {-74.0f,  10.0f, 13.0f, 46.0f, Color{24, 28, 48, 255}},
    };
    for (const auto& t : towers) {
        DrawCube(Vector3{t.x, t.h * 0.5f - 8.0f, t.z}, t.w, t.h, t.w, t.c);
        // Neon rooftop beacon strip
        DrawCube(Vector3{t.x, t.h - 8.5f, t.z}, t.w + 0.3f, 0.65f, t.w + 0.3f, Color{235, 58, 96, 255});
    }

    // 4. Concrete structural pillars & median islands (with non-coplanar hazard collars)
    for (const BoxObstacle& obs : garage.Obstacles()) {
        const float sx = obs.halfSize.x * 2.0f;
        const float sz = obs.halfSize.y * 2.0f;

        if (obs.isPillar) {
            // Raised concrete base curb collar
            DrawCube(Vector3{obs.center.x, GarageLayers::kCurbHeight * 0.5f, obs.center.y},
                     sx + 0.32f, GarageLayers::kCurbHeight, sz + 0.32f, Color{92, 96, 104, 255});

            // Main concrete shaft
            DrawCube(Vector3{obs.center.x, obs.height * 0.5f, obs.center.y},
                     sx, obs.height, sz, Color{78, 82, 90, 255});

            // Yellow & charcoal Japanese hazard bands offset cleanly outside shaft
            const float bx = sx + GarageLayers::kStripeOutset * 2.0f;
            const float bz = sz + GarageLayers::kStripeOutset * 2.0f;
            DrawCube(Vector3{obs.center.x, 0.95f, obs.center.y}, bx, 0.55f, bz, Color{234, 184, 34, 255});
            DrawCube(Vector3{obs.center.x, 1.32f, obs.center.y}, bx + 0.01f, 0.16f, bz + 0.01f, Color{30, 32, 36, 255});
            DrawCube(Vector3{obs.center.x, 0.58f, obs.center.y}, bx + 0.01f, 0.16f, bz + 0.01f, Color{30, 32, 36, 255});

            // Capital beam bracket at ceiling
            DrawCube(Vector3{obs.center.x, obs.height - 0.28f, obs.center.y},
                     sx + 0.45f, 0.48f, sz + 0.45f, Color{62, 66, 74, 255});
        } else {
            // Low concrete median island with yellow top paint
            DrawCube(Vector3{obs.center.x, obs.height * 0.5f, obs.center.y},
                     sx, obs.height, sz, Color{88, 92, 98, 255});
            DrawCube(Vector3{obs.center.x, obs.height + 0.02f, obs.center.y},
                     sx - 0.12f, 0.04f, sz - 0.12f, Color{226, 176, 36, 255});
        }
    }

    // 5. Overhead concrete ceiling slab, ribs, and fluorescent strip fixtures
    DrawCube(Vector3{0.0f, GarageLayers::kCeilingY + 0.22f, 0.0f}, w + 1.0f, 0.36f, l + 1.0f, Color{36, 39, 46, 255});

    for (float x = -32.0f; x <= 32.0f; x += 16.0f) {
        DrawCube(Vector3{x, GarageLayers::kCeilingY - 0.16f, 0.0f}, 0.65f, 0.34f, l, Color{52, 56, 64, 255});
    }

    for (const CeilingLight& light : garage.Lights()) {
        const Color tubeCol = light.warmTint ? Color{255, 244, 224, 255} : Color{216, 242, 255, 255};
        // Housing mounted flush below ceiling
        DrawCube(Vector3{light.pos.x, GarageLayers::kCeilingY - 0.06f, light.pos.y},
                 light.length + 0.2f, 0.08f, 0.36f, Color{48, 52, 60, 255});
        // Glowing diffuser bar cleanly below housing
        DrawCube(Vector3{light.pos.x, GarageLayers::kCeilingY - 0.13f, light.pos.y},
                 light.length, 0.05f, 0.22f, tubeCol);
    }
}

void GameRenderer::DrawSkidsAndSmoke(const Rx7Simulation& sim) {
    // Persistent tire skidmarks rendered strictly at kSkidY (0.026) above markings (0.014)
    for (const SkidSegment& seg : sim.Skids()) {
        const unsigned char a = static_cast<unsigned char>(Clamp(seg.alpha * 195.0f, 20.0f, 200.0f));
        const Color col{14, 15, 18, a};
        const Vec2 dir = seg.end - seg.start;
        const float len = Length(dir);
        if (len < 0.02f) continue;

        const Vec2 mid = (seg.start + seg.end) * 0.5f;
        const float angleDeg = -std::atan2(dir.y, dir.x) * kRadToDeg;

        rlPushMatrix();
        rlTranslatef(mid.x, GarageLayers::kSkidY, mid.y);
        rlRotatef(angleDeg, 0.0f, 1.0f, 0.0f);
        DrawCube(Vector3{0.0f, 0.0f, 0.0f}, len + 0.06f, 0.004f, 0.24f, col);
        rlPopMatrix();
    }

    // Tire smoke puffs
    for (const SmokePuff& p : sim.Smoke()) {
        const float frac = Clamp(p.life / p.maxLife, 0.0f, 1.0f);
        const unsigned char a = static_cast<unsigned char>(frac * 115.0f);
        DrawSphere(Vector3{p.pos.x, p.pos.y, p.pos.z}, p.radius, Color{215, 222, 232, a});
    }
}

void GameRenderer::DrawRx7Model(const CarState& car) {
    // Ground contact shadow cleanly above markings/skids? No: sits at 0.019 between markings & skids
    rlPushMatrix();
    rlTranslatef(car.pos.x, 0.001f, car.pos.y);
    rlRotatef(-car.yaw * kRadToDeg, 0.0f, 1.0f, 0.0f);

    // Subtle soft dark underbody shadow (non-coplanar at y = 0.032)
    DrawCube(Vector3{0.0f, 0.032f, 0.0f}, 4.18f, 0.004f, 1.72f, Color{8, 9, 12, 165});

    // Wheels stay grounded to the garage deck while chassis pitches & rolls above them!
    const float halfWb = Rx7Simulation::kWheelbase * 0.50f;
    const float halfTr = Rx7Simulation::kTrackWidth * 0.50f;
    const float steerDeg = -car.steerAngle * kRadToDeg;
    const float spinDeg = -car.wheelSpin * kRadToDeg;

    DrawWheelAssembly( halfWb, 0.315f, -halfTr, steerDeg, spinDeg, true);
    DrawWheelAssembly( halfWb, 0.315f,  halfTr, steerDeg, spinDeg, true);
    DrawWheelAssembly(-halfWb, 0.315f, -halfTr, 0.0f,     spinDeg, false);
    DrawWheelAssembly(-halfWb, 0.315f,  halfTr, 0.0f,     spinDeg, false);

    // Suspended Mazda RX-7 (FD3S) Body — tilts with live weight transfer pitch & roll!
    rlPushMatrix();
    rlTranslatef(0.0f, 0.42f, 0.0f);
    rlRotatef(car.pitchRad * kRadToDeg, 0.0f, 0.0f, 1.0f); // Nose dive / squat
    rlRotatef(car.rollRad * kRadToDeg,  1.0f, 0.0f, 0.0f); // Lateral cornering roll

    // Iconic Sunburst Yellow / Competition Yellow Mica FD3S paint (with red impact tint)
    const bool hitFlash = car.impactFlashTimer > 0.05f;
    const Color bodyMain   = hitFlash ? Color{245, 92, 68, 255}  : Color{244, 198, 28, 255};
    const Color bodyShade  = hitFlash ? Color{198, 62, 46, 255}  : Color{206, 160, 18, 255};
    const Color carbonDark = Color{24, 26, 32, 255};
    const Color glassTint  = Color{26, 36, 48, 235};

    // Lower chassis tub & flared FD fenders
    DrawCube(Vector3{0.0f, 0.16f, 0.0f}, 4.18f, 0.42f, 1.72f, bodyMain);
    // Carbon front splitter & side skirts
    DrawCube(Vector3{ 2.02f, -0.05f, 0.0f}, 0.32f, 0.07f, 1.74f, carbonDark);
    DrawCube(Vector3{ 0.00f, -0.05f, 0.0f}, 2.45f, 0.06f, 1.76f, carbonDark);
    // Rear diffuser
    DrawCube(Vector3{-1.98f, -0.02f, 0.0f}, 0.28f, 0.14f, 1.56f, carbonDark);

    // Sculpted low FD wedge hood (sloping gently forward)
    rlPushMatrix();
    rlTranslatef(1.08f, 0.38f, 0.0f);
    rlRotatef(-6.5f, 0.0f, 0.0f, 1.0f);
    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 1.78f, 0.20f, 1.56f, bodyMain);
    // Twin hood vents
    DrawCube(Vector3{0.10f, 0.108f, -0.34f}, 0.46f, 0.02f, 0.24f, carbonDark);
    DrawCube(Vector3{0.10f, 0.108f,  0.34f}, 0.46f, 0.02f, 0.24f, carbonDark);
    rlPopMatrix();

    // Signature FD3S Pop-Up Headlights (raised & glowing white!)
    for (float side : {-0.54f, 0.54f}) {
        DrawCube(Vector3{1.62f, 0.44f, side}, 0.30f, 0.18f, 0.34f, bodyShade);
        DrawCube(Vector3{1.78f, 0.44f, side}, 0.04f, 0.12f, 0.26f, Color{245, 250, 255, 255});
    }
    // Lower front bumper fog/turn lamp pods
    DrawCube(Vector3{2.10f, 0.15f, -0.58f}, 0.03f, 0.08f, 0.30f, Color{255, 198, 72, 255});
    DrawCube(Vector3{2.10f, 0.15f,  0.58f}, 0.03f, 0.08f, 0.30f, Color{255, 198, 72, 255});
    // Front intercooler grille opening
    DrawCube(Vector3{2.10f, 0.08f, 0.0f}, 0.04f, 0.18f, 0.78f, Color{20, 22, 26, 255});

    // Double-bubble curved cabin greenhouse
    DrawCube(Vector3{-0.22f, 0.62f, 0.0f}, 1.65f, 0.44f, 1.32f, glassTint);
    DrawCube(Vector3{-0.26f, 0.85f, 0.0f}, 1.18f, 0.07f, 1.24f, bodyMain); // Roof panel
    // Sloped windshield
    rlPushMatrix();
    rlTranslatef(0.56f, 0.61f, 0.0f);
    rlRotatef(-34.0f, 0.0f, 0.0f, 1.0f);
    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 0.72f, 0.06f, 1.28f, glassTint);
    rlPopMatrix();
    // Sloped fastback rear hatch
    rlPushMatrix();
    rlTranslatef(-1.12f, 0.60f, 0.0f);
    rlRotatef(26.0f, 0.0f, 0.0f, 1.0f);
    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 0.96f, 0.06f, 1.28f, glassTint);
    rlPopMatrix();

    // Signature FD3S curved rear wing
    DrawCube(Vector3{-1.82f, 0.60f, -0.66f}, 0.24f, 0.34f, 0.08f, bodyShade);
    DrawCube(Vector3{-1.82f, 0.60f,  0.66f}, 0.24f, 0.34f, 0.08f, bodyShade);
    DrawCube(Vector3{-1.88f, 0.76f,  0.00f}, 0.30f, 0.07f, 1.66f, bodyMain);

    // Smoked FD3S rear taillight bar & glowing dual circular brake lamps
    DrawCube(Vector3{-2.10f, 0.25f, 0.0f}, 0.04f, 0.16f, 1.54f, Color{34, 16, 20, 255});
    const Color tailGlow = car.brakeLightsOn ? Color{255, 36, 36, 255} : Color{175, 24, 30, 255};
    DrawCube(Vector3{-2.125f, 0.25f, -0.52f}, 0.02f, 0.11f, 0.38f, tailGlow);
    DrawCube(Vector3{-2.125f, 0.25f,  0.52f}, 0.02f, 0.11f, 0.38f, tailGlow);

    // Titanium exhaust tip + rotary lift-off blue/orange backfire flame!
    DrawCube(Vector3{-2.14f, -0.02f, 0.44f}, 0.22f, 0.11f, 0.12f, Color{155, 164, 178, 255});
    if (car.backfireTimer > 0.02f) {
        const float flameLen = 0.38f + car.backfireTimer * 1.4f;
        DrawCube(Vector3{-2.28f - flameLen * 0.5f, -0.02f, 0.44f}, flameLen, 0.14f, 0.14f, Color{255, 138, 36, 230});
        DrawCube(Vector3{-2.24f - flameLen * 0.25f, -0.02f, 0.44f}, flameLen * 0.5f, 0.09f, 0.09f, Color{110, 196, 255, 245});
    }

    rlPopMatrix(); // end suspended body
    rlPopMatrix(); // end car transform
}

void GameRenderer::DrawHud(const Rx7Simulation& sim, const HudLayout& layout, bool isMuted) {
    const CarState& car = sim.State();
    const Color panelBg{12, 16, 24, 208};
    const Color panelBorder{74, 88, 114, 210};
    const Color accentYellow{244, 198, 28, 255};
    const Color accentCyan{78, 214, 242, 255};
    const Color accentRed{242, 68, 76, 255};

    auto drawPanel = [&](const RectF& r, Color border) {
        if (r.w <= 1.0f || r.h <= 1.0f) return;
        DrawRectangleRounded(Rectangle{r.x, r.y, r.w, r.h}, 0.14f, 6, panelBg);
        DrawRectangleRoundedLinesEx(Rectangle{r.x, r.y, r.w, r.h}, 0.14f, 6, 1.5f, border);
    };

    // -------------------------------------------------------------------------
    // 1. Score Panel (Top-Left)
    // -------------------------------------------------------------------------
    drawPanel(layout.scorePanel, car.isDrifting ? accentYellow : panelBorder);
    {
        const float x = layout.scorePanel.x + 10.0f * layout.scale;
        const float y = layout.scorePanel.y + 8.0f * layout.scale;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "SCORE  %.0f", car.totalScore);
        DrawText(buf, static_cast<int>(x), static_cast<int>(y), layout.fontBody, RAYWHITE);

        std::snprintf(buf, sizeof(buf), "BEST   %.0f", car.bestDriftScore);
        DrawText(buf, static_cast<int>(x), static_cast<int>(y + layout.fontBody + 4), layout.fontSmall, Color{176, 186, 204, 255});

        const char* camLabel = (camMode_ == CameraMode::Chase) ? "CAM: CHASE"
                             : (camMode_ == CameraMode::LowDrift) ? "CAM: DRIFT" : "CAM: HOOD";
        DrawText(camLabel, static_cast<int>(x), static_cast<int>(y + layout.fontBody + layout.fontSmall + 10), layout.fontSmall, accentCyan);
    }

    // -------------------------------------------------------------------------
    // 2. Clickable Mute Pill (Top-Right)
    // -------------------------------------------------------------------------
    const Color muteBorder = isMuted ? accentRed : accentCyan;
    drawPanel(layout.muteButton, muteBorder);
    {
        const char* txt = isMuted ? "[M] MUTED" : "[M] AUDIO ON";
        const int tw = MeasureText(txt, layout.fontSmall);
        const int tx = static_cast<int>(layout.muteButton.x + (layout.muteButton.w - tw) * 0.5f);
        const int ty = static_cast<int>(layout.muteButton.y + (layout.muteButton.h - layout.fontSmall) * 0.5f);
        DrawText(txt, tx, ty, layout.fontSmall, isMuted ? accentRed : RAYWHITE);
    }

    // -------------------------------------------------------------------------
    // 3. Active Drift Combo Banner (Center-Top)
    // -------------------------------------------------------------------------
    if ((car.isDrifting || car.currentDriftScore > 1.0f) && layout.driftBanner.w > 1.0f) {
        drawPanel(layout.driftBanner, car.pillarProximityActive ? accentCyan : accentYellow);
        char buf[80];
        if (car.pillarProximityActive) {
            std::snprintf(buf, sizeof(buf), "+%.0f  x%.1f  PILLAR CLIP!", car.currentDriftScore, car.comboMultiplier);
        } else {
            std::snprintf(buf, sizeof(buf), "DRIFT +%.0f  x%.1f  (%.0f deg)",
                          car.currentDriftScore, car.comboMultiplier, std::fabs(car.slipAngleDeg));
        }
        const int tw = MeasureText(buf, layout.fontSmall);
        const int tx = static_cast<int>(layout.driftBanner.x + (layout.driftBanner.w - tw) * 0.5f);
        const int ty = static_cast<int>(layout.driftBanner.y + (layout.driftBanner.h - layout.fontSmall) * 0.5f);
        DrawText(buf, tx, ty, layout.fontSmall, car.pillarProximityActive ? accentCyan : accentYellow);
    }

    // -------------------------------------------------------------------------
    // 4. Telemetry Panel (Bottom-Right): Speed, Gear, 13B-REW Tach, Weight G-Ball
    // -------------------------------------------------------------------------
    drawPanel(layout.telemetryPanel, panelBorder);
    {
        const float px = layout.telemetryPanel.x + 12.0f * layout.scale;
        const float py = layout.telemetryPanel.y + 10.0f * layout.scale;

        char speedBuf[32];
        std::snprintf(speedBuf, sizeof(speedBuf), "%3.0f km/h", car.speedKmh);
        DrawText(speedBuf, static_cast<int>(px), static_cast<int>(py), layout.fontTitle, RAYWHITE);

        char gearBuf[24];
        if (car.gear < 0) std::snprintf(gearBuf, sizeof(gearBuf), "GEAR R");
        else              std::snprintf(gearBuf, sizeof(gearBuf), "GEAR %d", car.gear);
        DrawText(gearBuf, static_cast<int>(px), static_cast<int>(py + layout.fontTitle + 4), layout.fontSmall, accentYellow);

        // RPM bar with 7500-8500 RPM rotary redline zone
        const float barW = layout.showWeightBall
            ? (layout.telemetryPanel.w - 94.0f * layout.scale)
            : (layout.telemetryPanel.w - 24.0f * layout.scale);
        const float barH = std::max(8.0f, 12.0f * layout.scale);
        const float barY = layout.telemetryPanel.Bottom() - barH - 12.0f * layout.scale;
        const float rpmFrac = Clamp(car.rpm / 8600.0f, 0.0f, 1.0f);

        DrawRectangle(static_cast<int>(px), static_cast<int>(barY), static_cast<int>(barW), static_cast<int>(barH), Color{34, 38, 48, 255});
        const Color rpmCol = (car.rpm > 7400.0f) ? accentRed : (car.rpm > 5600.0f ? accentYellow : accentCyan);
        DrawRectangle(static_cast<int>(px), static_cast<int>(barY), static_cast<int>(barW * rpmFrac), static_cast<int>(barH), rpmCol);

        char rpmTxt[32];
        std::snprintf(rpmTxt, sizeof(rpmTxt), "13B-REW  %.0f RPM", car.rpm);
        DrawText(rpmTxt, static_cast<int>(px), static_cast<int>(barY - layout.fontSmall - 3), layout.fontSmall, Color{190, 200, 215, 255});

        // Live Weight-Transfer G-Ball (shows longitudinal dive/squat + lateral roll load)
        if (layout.showWeightBall) {
            const float radius = Clamp(26.0f * layout.scale, 18.0f, 34.0f);
            const float cx = layout.telemetryPanel.Right() - radius - 14.0f * layout.scale;
            const float cy = layout.telemetryPanel.y + layout.telemetryPanel.h * 0.50f;

            DrawCircleLines(static_cast<int>(cx), static_cast<int>(cy), radius, Color{95, 108, 132, 220});
            DrawLine(static_cast<int>(cx - radius), static_cast<int>(cy), static_cast<int>(cx + radius), static_cast<int>(cy), Color{64, 72, 92, 180});
            DrawLine(static_cast<int>(cx), static_cast<int>(cy - radius), static_cast<int>(cx), static_cast<int>(cy + radius), Color{64, 72, 92, 180});

            const float gx = Clamp((car.rightLoadFrac - 0.50f) / 0.28f, -1.0f, 1.0f);
            const float gy = Clamp(-(car.frontLoadFrac - 0.50f) / 0.24f, -1.0f, 1.0f);
            DrawCircle(static_cast<int>(cx + gx * (radius - 4.0f)),
                       static_cast<int>(cy + gy * (radius - 4.0f)),
                       std::max(3.5f, 4.5f * layout.scale),
                       accentYellow);
            DrawText("WT", static_cast<int>(cx - 8), static_cast<int>(cy - radius - layout.fontSmall - 1), layout.fontSmall, Color{150, 162, 182, 255});
        }
    }

    // -------------------------------------------------------------------------
    // 5. Responsive Controls Legend (Bottom-Left or Narrow Single-Line Strip)
    // -------------------------------------------------------------------------
    if (layout.showControlsPanel && layout.controlsPanel.w > 1.0f) {
        drawPanel(layout.controlsPanel, WithAlpha(panelBorder, 175));
        const float x = layout.controlsPanel.x + 10.0f * layout.scale;
        const float y = layout.controlsPanel.y + 8.0f * layout.scale;

        if (layout.narrowMode) {
            DrawText("WASD/Arr: Drive | Space: Drift | R: Reset | C: Cam | M: Mute",
                     static_cast<int>(x),
                     static_cast<int>(layout.controlsPanel.y + (layout.controlsPanel.h - layout.fontSmall) * 0.5f),
                     layout.fontSmall,
                     Color{208, 216, 228, 255});
        } else {
            DrawText("W/S or Up/Down : Throttle / Brake", static_cast<int>(x), static_cast<int>(y), layout.fontSmall, RAYWHITE);
            DrawText("A/D or Left/Right : Steer  |  Space : Handbrake", static_cast<int>(x), static_cast<int>(y + layout.fontSmall + 4), layout.fontSmall, RAYWHITE);
            DrawText("R : Restart  |  C : Camera  |  M : Mute Audio", static_cast<int>(x), static_cast<int>(y + (layout.fontSmall + 4) * 2), layout.fontSmall, accentCyan);
        }
    }
}

} // namespace rx7
'''

# -----------------------------------------------------------------------------
# src/main.cpp
# -----------------------------------------------------------------------------
files["src/main.cpp"] = r'''#include "audio_synth.hpp"
#include "car_physics.hpp"
#include "garage.hpp"
#include "hud_layout.hpp"
#include "renderer.hpp"

#include "raylib.h"
#include <algorithm>

namespace {

rx7::AudioSynth* gAudioSynth = nullptr;

void RotaryAudioCallback(void* bufferData, unsigned int frames) {
    if (gAudioSynth && bufferData) {
        gAudioSynth->RenderMonoFloat(static_cast<float*>(bufferData), frames);
    }
}

rx7::ControlInput PollControls() {
    rx7::ControlInput in;
    if (IsKeyDown(KEY_W) || IsKeyDown(KEY_UP))    in.throttle = 1.0f;
    if (IsKeyDown(KEY_S) || IsKeyDown(KEY_DOWN))  in.brake = 1.0f;
    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT))  in.steer -= 1.0f;
    if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) in.steer += 1.0f;
    in.handbrake = IsKeyDown(KEY_SPACE);
    return in;
}

} // namespace

int main() {
    // Enable resizable window, 4x MSAA anti-aliasing, and VSync to prevent shimmer/flicker
    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT | FLAG_VSYNC_HINT);
    InitWindow(1280, 720, "Tokyo RX-7 Drift — Shuto Parking Garage");
    SetWindowMinSize(420, 320);

    // Initialize procedural rotary + tire audio stream (44.1 kHz, 32-bit float mono)
    InitAudioDevice();
    SetAudioStreamBufferSizeDefault(1024);
    rx7::AudioSynth audioSynth(44100.0f);
    gAudioSynth = &audioSynth;

    AudioStream audioStream = LoadAudioStream(44100, 32, 1);
    SetAudioStreamCallback(audioStream, RotaryAudioCallback);
    PlayAudioStream(audioStream);

    rx7::TokyoGarage garage;
    rx7::Rx7Simulation sim;
    rx7::GameRenderer renderer;

    sim.Reset(garage);
    renderer.ResetCamera(sim.State());

    constexpr float kFixedDt = 1.0f / 120.0f;
    float accumulator = 0.0f;

    while (!WindowShouldClose()) {
        const float frameDt = std::min(GetFrameTime(), 0.05f);
        accumulator += frameDt;

        const rx7::HudLayout hudLayout = rx7::ComputeHudLayout(GetScreenWidth(), GetScreenHeight());

        // Instant actions: Restart (R), Mute toggle (M or click HUD pill), Camera (C)
        if (IsKeyPressed(KEY_R)) {
            sim.Reset(garage);
            renderer.ResetCamera(sim.State());
            accumulator = 0.0f;
        }
        if (IsKeyPressed(KEY_M)) {
            audioSynth.ToggleMute();
        }
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
            const Vector2 mp = GetMousePosition();
            if (hudLayout.muteButton.Contains(mp.x, mp.y)) {
                audioSynth.ToggleMute();
            }
        }
        if (IsKeyPressed(KEY_C)) {
            renderer.CycleCameraMode();
        }

        const rx7::ControlInput input = PollControls();

        // Fixed-timestep 120 Hz physics stepping for crisp, flicker-free stability
        float peakImpact = 0.0f;
        while (accumulator >= kFixedDt) {
            sim.Step(kFixedDt, input, garage);
            peakImpact = std::max(peakImpact, sim.State().lastImpactSpeed);
            accumulator -= kFixedDt;
        }

        // Push real-time telemetry to procedural rotary/tire audio engine
        const rx7::CarState& st = sim.State();
        rx7::AudioTelemetry tele;
        tele.rpm = st.rpm;
        tele.throttle = input.throttle;
        tele.boost = st.boost;
        tele.bovTimer = st.bovTimer;
        tele.tireSlip = st.rearTireSlip;
        tele.speedKmh = st.speedKmh;
        tele.impactSpeed = peakImpact;
        audioSynth.PushTelemetry(tele);

        renderer.UpdateCamera(frameDt, st, garage);

        BeginDrawing();
        renderer.DrawWorld(sim, garage);
        renderer.DrawHud(sim, hudLayout, audioSynth.IsMuted());
        EndDrawing();
    }

    StopAudioStream(audioStream);
    gAudioSynth = nullptr;
    UnloadAudioStream(audioStream);
    CloseAudioDevice();
    CloseWindow();
    return 0;
}
'''

# -----------------------------------------------------------------------------
# tests/test_suite.cpp
# -----------------------------------------------------------------------------
files["tests/test_suite.cpp"] = r'''#include "audio_synth.hpp"
#include "car_physics.hpp"
#include "garage.hpp"
#include "hud_layout.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void Check(bool cond, const std::string& name, const std::string& detail = "") {
    if (cond) {
        std::cout << "[PASS] " << name << "\n";
    } else {
        ++gFailures;
        std::cerr << "[FAIL] " << name;
        if (!detail.empty()) std::cerr << " -> " << detail;
        std::cerr << "\n";
    }
}

void TestSteeringWeightTransferAndDrift() {
    rx7::TokyoGarage garage;
    rx7::Rx7Simulation sim;
    sim.Reset(garage);

    const float dt = 1.0f / 120.0f;

    // 1. Straight-line launch -> positive speed, rear squat weight transfer (frontLoadFrac < 0.50)
    rx7::ControlInput accel{1.0f, 0.0f, 0.0f, false};
    for (int i = 0; i < 180; ++i) sim.Step(dt, accel, garage);
    const float launchSpeed = sim.State().speedMs;
    const float squatFrontFrac = sim.State().frontLoadFrac;
    const float squatPitch = sim.State().pitchRad;
    Check(launchSpeed > 10.0f, "Straight launch reaches drift entry speed",
          "speed=" + std::to_string(launchSpeed));
    Check(squatFrontFrac < 0.48f && squatPitch > 0.005f,
          "Acceleration shifts weight rearward & pitches nose up (squat)",
          "frontFrac=" + std::to_string(squatFrontFrac) + " pitch=" + std::to_string(squatPitch));

    // 2. Hard braking shifts weight onto front axle (nose dive)
    rx7::ControlInput brake{0.0f, 1.0f, 0.0f, false};
    for (int i = 0; i < 40; ++i) sim.Step(dt, brake, garage);
    Check(sim.State().frontLoadFrac > 0.54f && sim.State().pitchRad < -0.005f,
          "Braking shifts weight forward & induces nose dive",
          "frontFrac=" + std::to_string(sim.State().frontLoadFrac) + " pitch=" + std::to_string(sim.State().pitchRad));

    // 3. Re-accelerate and initiate a controlled right-hand drift with handbrake + countersteer
    sim.Reset(garage);
    for (int i = 0; i < 200; ++i) sim.Step(dt, accel, garage);

    // Initiate right turn + brief handbrake flick
    rx7::ControlInput initiate{0.6f, 0.0f, 1.0f, true};
    for (int i = 0; i < 35; ++i) sim.Step(dt, initiate, garage);

    // Hold throttle & modulate steering to sustain controlled slide
    float peakSlipDeg = 0.0f;
    bool drifted = false;
    float maxLatTransfer = 0.0f;
    for (int i = 0; i < 140; ++i) {
        rx7::ControlInput hold{0.85f, 0.0f, (sim.State().slipAngleDeg < -26.0f) ? -0.4f : 0.65f, false};
        sim.Step(dt, hold, garage);
        peakSlipDeg = std::max(peakSlipDeg, std::fabs(sim.State().slipAngleDeg));
        maxLatTransfer = std::max(maxLatTransfer, std::fabs(sim.State().rightLoadFrac - 0.50f));
        if (sim.State().isDrifting) drifted = true;
    }

    Check(drifted && peakSlipDeg >= 14.0f && peakSlipDeg < 85.0f,
          "Controllable drift slide initiated and sustained without uncontrolled spin",
          "peakSlipDeg=" + std::to_string(peakSlipDeg));
    Check(maxLatTransfer > 0.05f, "Cornering produces measurable lateral weight transfer",
          "maxLatDelta=" + std::to_string(maxLatTransfer));
    Check(!sim.Skids().empty(), "Drifting deposits persistent rubber skidmarks");
}

void TestGarageCollisionsAndRestart() {
    rx7::TokyoGarage garage;
    rx7::Rx7Simulation sim;
    sim.Reset(garage);

    const float dt = 1.0f / 120.0f;

    // 1. Place RX-7 aimed directly at pillar (-8, 10) and drive straight into it
    sim.MutableStateForTests().pos = {-15.0f, 10.0f};
    sim.MutableStateForTests().yaw = 0.0f;
    sim.MutableStateForTests().vel = {14.0f, 0.0f};

    bool hitRecorded = false;
    float maxImpact = 0.0f;
    for (int i = 0; i < 120; ++i) {
        sim.Step(dt, {1.0f, 0.0f, 0.0f, false}, garage);
        if (sim.State().lastImpactSpeed > 1.0f) {
            hitRecorded = true;
            maxImpact = std::max(maxImpact, sim.State().lastImpactSpeed);
        }
    }
    Check(hitRecorded && maxImpact > 4.0f, "Pillar collision detected with realistic impact speed",
          "maxImpact=" + std::to_string(maxImpact));
    // Ensure car did not tunnel through pillar center (-8, 10)
    Check(sim.State().pos.x < -8.8f, "Car prevented from tunneling through structural pillar",
          "pos.x=" + std::to_string(sim.State().pos.x));

    // 2. Perimeter wall containment test
    sim.MutableStateForTests().pos = {garage.HalfWidth() - 4.0f, 0.0f};
    sim.MutableStateForTests().yaw = 0.0f;
    sim.MutableStateForTests().vel = {18.0f, 0.0f};
    for (int i = 0; i < 80; ++i) {
        sim.Step(dt, {1.0f, 0.0f, 0.0f, false}, garage);
    }
    Check(sim.State().pos.x <= garage.HalfWidth() - rx7::Rx7Simulation::kHalfLength + 0.1f,
          "Perimeter wall stops RX-7 cleanly inside garage deck",
          "pos.x=" + std::to_string(sim.State().pos.x));

    // 3. Restart (R) cleanly resets pose, velocities, suspension, skids, and active score
    sim.Reset(garage);
    const rx7::CarState& r = sim.State();
    Check(std::fabs(r.pos.x - garage.SpawnPosition().x) < 1e-4f &&
          std::fabs(r.pos.y - garage.SpawnPosition().y) < 1e-4f &&
          r.speedMs < 1e-4f &&
          std::fabs(r.yawRate) < 1e-4f &&
          std::fabs(r.pitchRad) < 1e-4f &&
          std::fabs(r.rollRad) < 1e-4f &&
          r.currentDriftScore == 0.0f &&
          sim.Skids().empty(),
          "Restart resets pose, velocities, suspension springs, skids, and active combo cleanly");
}

void TestResponsiveHudScaling() {
    struct Viewport { int w; int h; const char* label; };
    const std::vector<Viewport> viewports = {
        {1920, 1080, "1920x1080 Full HD"},
        {1280, 720,  "1280x720 Default"},
        {800,  600,  "800x600 Compact"},
        {540,  800,  "540x800 Narrow Portrait"},
        {480,  720,  "480x720 Narrow Split"},
        {1400, 420,  "1400x420 Short Ultrawide"},
        {420,  320,  "420x320 Minimum Window"}
    };

    for (const auto& vp : viewports) {
        rx7::HudLayout l = rx7::ComputeHudLayout(vp.w, vp.h);
        std::vector<rx7::RectF> activePanels = {l.scorePanel, l.muteButton, l.telemetryPanel};
        if (l.showControlsPanel && l.controlsPanel.w > 0.0f) activePanels.push_back(l.controlsPanel);
        if (l.driftBanner.w > 0.0f) activePanels.push_back(l.driftBanner);

        bool allInBounds = true;
        for (const auto& r : activePanels) {
            if (r.x < 0.0f || r.y < 0.0f || r.Right() > static_cast<float>(vp.w) + 0.5f ||
                r.Bottom() > static_cast<float>(vp.h) + 0.5f || r.w < 40.0f || r.h < 20.0f) {
                allInBounds = false;
            }
        }

        bool noOverlaps = true;
        for (std::size_t i = 0; i < activePanels.size(); ++i) {
            for (std::size_t j = i + 1; j < activePanels.size(); ++j) {
                if (activePanels[i].Overlaps(activePanels[j])) {
                    noOverlaps = false;
                }
            }
        }

        Check(allInBounds && noOverlaps && l.fontSmall >= 10 && l.muteButton.w >= 100.0f,
              std::string("HUD bounds & zero overlap verified for ") + vp.label);
    }
}

void TestZFightingAndDepthInvariants() {
    using namespace rx7::GarageLayers;
    const bool strictOrder = (kFloorY < kMarkingY) && (kMarkingY < kSkidY) && (kSkidY < kCurbHeight);
    const bool minGap = (kMarkingY - kFloorY >= 0.01f) && (kSkidY - kMarkingY >= 0.01f) && (kStripeOutset >= 0.01f);
    const float clipRatio = kClipFar / kClipNear;

    Check(strictOrder && minGap,
          "Floor, painted markings, skidmarks, and hazard stripes have strict non-coplanar separation");
    Check(clipRatio <= 1500.0f && kClipNear >= 0.2f,
          "Depth clip plane ratio is tight (<= 1500:1) to prevent 24-bit z-fighting",
          "ratio=" + std::to_string(clipRatio));
}

void TestProceduralAudioAndMute() {
    rx7::AudioSynth synth(44100.0f);
    std::vector<float> buf(2048, 0.0f);

    // Render idle
    rx7::AudioTelemetry idle{1100.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    synth.PushTelemetry(idle);
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size()));

    auto computeRmsAndFinite = [](const std::vector<float>& b, bool& finiteOk, float& peak) {
        double sumSq = 0.0;
        peak = 0.0f;
        finiteOk = true;
        for (float v : b) {
            if (!std::isfinite(v)) finiteOk = false;
            peak = std::max(peak, std::fabs(v));
            sumSq += static_cast<double>(v) * static_cast<double>(v);
        }
        return static_cast<float>(std::sqrt(sumSq / static_cast<double>(b.size())));
    };

    bool finIdle = true;
    float peakIdle = 0.0f;
    float rmsIdle = computeRmsAndFinite(buf, finIdle, peakIdle);
    Check(finIdle && rmsIdle > 0.01f && peakIdle <= 0.96f,
          "Procedural 13B-REW idle audio renders finite, non-clipping waveform");

    // Render high-RPM drift with tire screech + BOV + impact
    rx7::AudioTelemetry drift{7900.0f, 1.0f, 0.9f, 0.3f, 0.85f, 74.0f, 6.5f};
    synth.PushTelemetry(drift);
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size()));
    bool finDrift = true;
    float peakDrift = 0.0f;
    float rmsDrift = computeRmsAndFinite(buf, finDrift, peakDrift);
    Check(finDrift && rmsDrift > rmsIdle && peakDrift <= 0.96f,
          "High-RPM rotary + tire screech + thud raises RMS cleanly without clipping");

    // Toggle mute and verify true silence after 12ms fade ramp
    synth.ToggleMute();
    Check(synth.IsMuted(), "Mute toggle updates state");
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size())); // Ramp out (~46ms > 12ms)
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size())); // Pure silence buffer
    bool finMute = true;
    float peakMute = 0.0f;
    computeRmsAndFinite(buf, finMute, peakMute);
    Check(finMute && peakMute < 1e-5f, "Muted audio stream outputs exact silence after smooth fade",
          "peakMute=" + std::to_string(peakMute));
}

} // namespace

int main() {
    std::cout << "=== Tokyo RX-7 Drift Automated Verification Suite ===\n";
    TestSteeringWeightTransferAndDrift();
    TestGarageCollisionsAndRestart();
    TestResponsiveHudScaling();
    TestZFightingAndDepthInvariants();
    TestProceduralAudioAndMute();

    if (gFailures == 0) {
        std::cout << "=== ALL TESTS PASSED ===\n";
        return 0;
    }
    std::cerr << "=== " << gFailures << " TEST(S) FAILED ===\n";
    return 1;
}
'''

# -----------------------------------------------------------------------------
# README.md
# -----------------------------------------------------------------------------
files["README.md"] = r'''# Tokyo RX-7 Drift (C++17 + Raylib 5.5)

A playable 3D drifting game set inside a midnight Tokyo concrete parking garage, starring a **Mazda RX-7 (FD3S)** with dynamic weight transfer, controllable slides, procedural 13B-REW rotary & tire screech audio, and a responsive HUD.

## Controls

| Key / Input | Action |
| :--- | :--- |
| `W` / `Up` | Throttle |
| `S` / `Down` | Brake / Reverse |
| `A` / `D` or `Left` / `Right` | Steer / Countersteer |
| `Space` | Handbrake (initiate tight slides) |
| `R` | Instant restart at garage launch bay |
| `C` | Cycle camera (Chase / Low Drift / Hood) |
| `M` or click `[M]` HUD pill | Mute / Unmute procedural audio |
| `Esc` | Quit |

## Build Instructions

Requires **CMake 3.16+** and a **C++17 compiler** (GCC, Clang, or MSVC). CMake automatically uses a local Raylib 5.x installation if present, or downloads Raylib 5.5 via `FetchContent`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release

```

### Run the Game

* **Linux / macOS:** `./build/tokyo_rx7_drift`
* **Windows:** `.\build\Release\tokyo_rx7_drift.exe`

### Run Automated Verification Tests

```bash
ctest --test-dir build --output-on-failure
# or directly:
./build/rx7_drift_tests

```

## Architecture Highlights

* **Weight Transfer & Controllable Drift (`src/car_physics.cpp`):** 50:50 static RX-7 balance with longitudinal (dive/squat) and lateral (roll) load transfer feeding both Pacejka-inspired front/rear tire slip forces and a damped spring-damper chassis attitude solver.
* **Tokyo Parking Garage (`src/garage.cpp`):** 92 m × 64 m concrete deck with 8 structural hazard-striped pillars, 2 median islands, open night-skyline parapets, overhead fluorescent lighting, and iterative 8-point OBB-vs-AABB collision resolution.
* **Procedural 13B-REW Rotary & Tire Audio (`src/audio_synth.cpp`):** Real-time 44.1 kHz lock-free synthesizer modeling dual-rotor firing harmonics, ported idle lope, twin-turbo spool whine, lift-off blow-off valve flutter, dual-bandpass rubber-on-concrete tire screech, impact thuds, and click-free mute ramping.
* **Responsive HUD & Anti-Z-Fighting (`src/hud_layout.cpp`, `src/renderer.cpp`):** Viewport-adaptive layout down to `420×320` with zero panel overlap, strict vertical layer separation (`FLOOR_Y = 0.000`, `MARKING_Y = 0.014`, `SKID_Y = 0.026`), tight depth clip planes (`0.25..320.0`), 4× MSAA, and 120 Hz fixed-timestep physics.
'''

for rel, content in files.items():
path = os.path.join(ROOT, rel)
with open(path, "w", encoding="utf-8") as f:
f.write(content)

print(f"Wrote {len(files)} project files to {ROOT}")

```

```text?code_stdout&code_event_index=2
Wrote 15 project files to /tmp/tokyo_rx7_drift


```

```python
import os, subprocess

ROOT = "/tmp/tokyo_rx7_drift"

# 1. Compile and run the full C++17 automated test suite against the real core sources
cmd_test = [
    "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
    f"-I{ROOT}/src",
    f"{ROOT}/src/garage.cpp",
    f"{ROOT}/src/car_physics.cpp",
    f"{ROOT}/src/audio_synth.cpp",
    f"{ROOT}/src/hud_layout.cpp",
    f"{ROOT}/tests/test_suite.cpp",
    "-o", "/tmp/rx7_drift_tests",
    "-lm"
]
res = subprocess.run(cmd_test, capture_output=True, text=True)
print("=== CORE + TEST SUITE COMPILE ===")
print("Return code:", res.returncode)
if res.stdout: print(res.stdout)
if res.stderr: print(res.stderr)

if res.returncode == 0:
    run = subprocess.run(["/tmp/rx7_drift_tests"], capture_output=True, text=True)
    print("=== TEST SUITE EXECUTION ===")
    print("Return code:", run.returncode)
    print(run.stdout)
    if run.stderr: print(run.stderr)

# 2. Strict syntax & type check of renderer.cpp and main.cpp against exact Raylib 5.5 C API declarations
MOCK_INC = "/tmp/raylib_mock_check"
os.makedirs(MOCK_INC, exist_ok=True)

with open(f"{MOCK_INC}/raylib.h", "w") as f:
    f.write(r'''#pragma once
#include <stdbool.h>

typedef struct Vector2 { float x; float y; } Vector2;
typedef struct Vector3 { float x; float y; float z; } Vector3;
typedef struct Color { unsigned char r; unsigned char g; unsigned char b; unsigned char a; } Color;
typedef struct Rectangle { float x; float y; float width; float height; } Rectangle;
typedef struct Camera3D { Vector3 position; Vector3 target; Vector3 up; float fovy; int projection; } Camera3D;
typedef struct AudioStream { void* buffer; void* processor; unsigned int sampleRate; unsigned int sampleSize; unsigned int channels; } AudioStream;
typedef void (*AudioCallback)(void *bufferData, unsigned int frames);

#define RAYWHITE (Color{245, 245, 245, 255})
#define CAMERA_PERSPECTIVE 0
#define FLAG_WINDOW_RESIZABLE 0x00000004
#define FLAG_MSAA_4X_HINT 0x00000020
#define FLAG_VSYNC_HINT 0x00000040

enum {
    KEY_SPACE = 32, KEY_A = 65, KEY_C = 67, KEY_D = 68, KEY_M = 77, KEY_R = 82, KEY_S = 83, KEY_W = 87,
    KEY_RIGHT = 262, KEY_LEFT = 263, KEY_DOWN = 264, KEY_UP = 265
};
enum { MOUSE_BUTTON_LEFT = 0 };

extern "C" {
void SetConfigFlags(unsigned int flags);
void InitWindow(int width, int height, const char *title);
void SetWindowMinSize(int width, int height);
void CloseWindow(void);
bool WindowShouldClose(void);
int GetScreenWidth(void);
int GetScreenHeight(void);
float GetFrameTime(void);
double GetTime(void);
void ClearBackground(Color color);
void BeginDrawing(void);
void EndDrawing(void);
void BeginMode3D(Camera3D camera);
void EndMode3D(void);
bool IsKeyDown(int key);
bool IsKeyPressed(int key);
bool IsMouseButtonPressed(int button);
Vector2 GetMousePosition(void);

void DrawPlane(Vector3 centerPos, Vector2 size, Color color);
void DrawLine3D(Vector3 startPos, Vector3 endPos, Color color);
void DrawCube(Vector3 position, float width, float height, float length, Color color);
void DrawCylinder(Vector3 position, float radiusTop, float radiusBottom, float height, int slices, Color color);
void DrawSphere(Vector3 centerPos, float radius, Color color);

void DrawRectangle(int posX, int posY, int width, int height, Color color);
void DrawRectangleRounded(Rectangle rec, float roundness, int segments, Color color);
void DrawRectangleRoundedLinesEx(Rectangle rec, float roundness, int segments, float lineThick, Color color);
void DrawCircle(int centerX, int centerY, float radius, Color color);
void DrawCircleLines(int centerX, int centerY, float radius, Color color);
void DrawLine(int startPosX, int startPosY, int endPosX, int endPosY, Color color);
void DrawText(const char *text, int posX, int posY, int fontSize, Color color);
int MeasureText(const char *text, int fontSize);

void InitAudioDevice(void);
void CloseAudioDevice(void);
void SetAudioStreamBufferSizeDefault(int size);
AudioStream LoadAudioStream(unsigned int sampleRate, unsigned int sampleSize, unsigned int channels);
void UnloadAudioStream(AudioStream stream);
void PlayAudioStream(AudioStream stream);
void StopAudioStream(AudioStream stream);
void SetAudioStreamCallback(AudioStream stream, AudioCallback callback);
}
''')

with open(f"{MOCK_INC}/rlgl.h", "w") as f:
    f.write(r'''#pragma once
extern "C" {
void rlPushMatrix(void);
void rlPopMatrix(void);
void rlTranslatef(float x, float y, float z);
void rlRotatef(float angle, float x, float y, float z);
void rlSetClipPlanes(double nearPlane, double farPlane);
}
''')

cmd_ui = [
    "g++", "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
    f"-I{ROOT}/src", f"-I{MOCK_INC}",
    f"{ROOT}/src/renderer.cpp",
    f"{ROOT}/src/main.cpp"
]
res2 = subprocess.run(cmd_ui, capture_output=True, text=True)
print("=== RENDERER + MAIN SYNTAX/TYPE CHECK ===")
print("Return code:", res2.returncode)
if res2.stdout: print(res2.stdout)
if res2.stderr: print(res2.stderr)


```

```text
=== CORE + TEST SUITE COMPILE ===
Return code: 0
=== TEST SUITE EXECUTION ===
Return code: 1
=== Tokyo RX-7 Drift Automated Verification Suite ===
[PASS] Straight launch reaches drift entry speed
[PASS] Acceleration shifts weight rearward & pitches nose up (squat)
[PASS] Braking shifts weight forward & induces nose dive
[PASS] Cornering produces measurable lateral weight transfer
[PASS] Drifting deposits persistent rubber skidmarks
[PASS] Pillar collision detected with realistic impact speed
[PASS] Car prevented from tunneling through structural pillar
[PASS] Perimeter wall stops RX-7 cleanly inside garage deck
[PASS] Restart resets pose, velocities, suspension springs, skids, and active combo cleanly
[PASS] HUD bounds & zero overlap verified for 1920x1080 Full HD
[PASS] HUD bounds & zero overlap verified for 1280x720 Default
[PASS] HUD bounds & zero overlap verified for 800x600 Compact
[PASS] HUD bounds & zero overlap verified for 540x800 Narrow Portrait
[PASS] HUD bounds & zero overlap verified for 480x720 Narrow Split
[PASS] HUD bounds & zero overlap verified for 1400x420 Short Ultrawide
[PASS] HUD bounds & zero overlap verified for 420x320 Minimum Window
[PASS] Floor, painted markings, skidmarks, and hazard stripes have strict non-coplanar separation
[PASS] Depth clip plane ratio is tight (<= 1500:1) to prevent 24-bit z-fighting
[PASS] Procedural 13B-REW idle audio renders finite, non-clipping waveform
[PASS] High-RPM rotary + tire screech + thud raises RMS cleanly without clipping
[PASS] Mute toggle updates state
[PASS] Muted audio stream outputs exact silence after smooth fade

[FAIL] Controllable drift slide initiated and sustained without uncontrolled spin -> peakSlipDeg=87.422165
=== 1 TEST(S) FAILED ===

=== RENDERER + MAIN SYNTAX/TYPE CHECK ===
Return code: 0


```

```python
import subprocess

ROOT = "/tmp/tokyo_rx7_drift"

car_physics_cpp = r'''#include "car_physics.hpp"

#include <algorithm>
#include <cmath>

namespace rx7 {

namespace {

// Smooth Pacejka-inspired lateral friction curve:
// Peaks around 11-14 deg slip and drops gradually so drifts remain wide and controllable.
float TireLateralForce(float slipAngleRad, float normalLoadN, float peakMu, float slideMu) {
    const float absSlip = std::fabs(slipAngleRad);
    const float stiffness = 7.4f;
    const float shape = 1.42f;
    const float raw = std::sin(shape * std::atan(stiffness * absSlip));
    const float slideBlend = Clamp((absSlip - 0.24f) / 0.55f, 0.0f, 1.0f);
    const float effectiveMu = Lerp(peakMu, slideMu, slideBlend);
    const float sign = (slipAngleRad >= 0.0f) ? 1.0f : -1.0f;
    return -sign * effectiveMu * normalLoadN * raw;
}

} // namespace

Rx7Simulation::Rx7Simulation() {
    smoke_.reserve(200);
}

float Rx7Simulation::NextRand01() {
    rngState_ ^= rngState_ << 13;
    rngState_ ^= rngState_ >> 17;
    rngState_ ^= rngState_ << 5;
    return static_cast<float>(rngState_ & 0xFFFFu) / 65535.0f;
}

void Rx7Simulation::Reset(const TokyoGarage& garage) {
    state_ = CarState{};
    state_.pos = garage.SpawnPosition();
    state_.yaw = garage.SpawnYaw();
    state_.frontLoadFrac = 0.50f;
    state_.rightLoadFrac = 0.50f;
    state_.rpm = 1050.0f;
    state_.gear = 1;

    skids_.clear();
    smoke_.clear();
    hasPrevSkidPos_ = false;
    smokeAccum_ = 0.0f;
}

void Rx7Simulation::Step(float dt, const ControlInput& input, const TokyoGarage& garage) {
    dt = Clamp(dt, 0.0005f, 0.05f);
    state_.lastImpactSpeed = 0.0f;

    const float c = std::cos(state_.yaw);
    const float s = std::sin(state_.yaw);
    const Vec2 fwd{c, s};
    const Vec2 right{-s, c};

    const float localVx = Dot(state_.vel, fwd);
    const float localVy = Dot(state_.vel, right);
    const float speed = Length(state_.vel);
    const float prevLocalVx = localVx;
    const float prevLocalVy = localVy;

    // 1. Speed-sensitive steering + subtle pneumatic-trail self-aligning caster when drifting
    const float maxSteer = 0.66f; // ~37.8 deg lock (drift-spec FD knuckle angle)
    const float speedFactor = 1.0f / (1.0f + speed * 0.020f);
    float desiredSteer = Clamp(input.steer, -1.0f, 1.0f) * maxSteer * Lerp(0.68f, 1.0f, speedFactor);

    // Subtle self-aligning caster torque toward velocity vector when steering is neutral
    if (speed > 4.0f && std::fabs(localVy) > 1.0f && std::fabs(input.steer) < 0.05f) {
        const float velSlip = std::atan2(localVy, std::max(std::fabs(localVx), 2.0f));
        desiredSteer = Clamp(velSlip * 0.55f, -0.48f, 0.48f);
    }

    const float steerRate = (std::fabs(desiredSteer) > std::fabs(state_.steerAngle)) ? 4.8f : 6.4f;
    state_.steerAngle = MoveToward(state_.steerAngle, desiredSteer, steerRate * dt);

    // 2. Normal loads from dynamic weight transfer (50:50 static RX-7 distribution)
    const float totalWeightN = kMassKg * kGravity;
    const float frontLoadN = totalWeightN * state_.frontLoadFrac;
    const float rearLoadN  = totalWeightN * (1.0f - state_.frontLoadFrac);

    // 3. Longitudinal propulsion / braking / reverse
    const float aDist = kWheelbase * 0.50f;
    const float bDist = kWheelbase * 0.50f;

    float driveForce = 0.0f;
    state_.brakeLightsOn = (input.brake > 0.08f) || input.handbrake;
    state_.reversing = false;

    if (input.throttle > 0.02f) {
        // Strong twin-turbo 13B midrange/top-end pull (~300 PS tuned FD3S)
        const float powerCurve = Lerp(1.10f, 0.72f, Clamp(speed / 44.0f, 0.0f, 1.0f));
        driveForce += input.throttle * 9400.0f * powerCurve;
    }

    if (input.brake > 0.02f) {
        if (localVx > 0.9f) {
            driveForce -= input.brake * 13800.0f;
        } else {
            state_.reversing = true;
            driveForce -= input.brake * 4400.0f;
        }
    }

    if (input.handbrake) {
        const float hbSign = (localVx >= 0.0f) ? 1.0f : -1.0f;
        if (std::fabs(localVx) > 0.25f) {
            driveForce -= hbSign * 3800.0f;
        }
    }

    // Aerodynamic drag + rolling resistance
    const float aeroDrag = -0.38f * localVx * std::fabs(localVx);
    const float rollingDrag = -165.0f * (std::fabs(localVx) > 0.05f ? (localVx > 0.0f ? 1.0f : -1.0f) : localVx * 20.0f);
    float totalLongForce = driveForce + aeroDrag + rollingDrag;

    // 4. Axle slip angles & Pacejka lateral tire forces
    if (speed > 0.35f || std::fabs(state_.yawRate) > 0.05f) {
        const float vxSafe = std::max(std::fabs(localVx), 1.4f);
        const float dirSign = (localVx >= -0.1f) ? 1.0f : -1.0f;

        const float alphaFront = std::atan2(localVy + state_.yawRate * aDist, vxSafe) - state_.steerAngle * dirSign;
        const float alphaRear  = std::atan2(localVy - state_.yawRate * bDist, vxSafe);

        // Grip coefficients tuned for polished Tokyo concrete garage decks:
        // Front bites eagerly under trail-braking weight transfer;
        // Rear steps out progressively under throttle or handbrake.
        const float frontPeakMu  = 1.24f;
        const float frontSlideMu = 1.04f;

        const float throttleOversteer = input.throttle * Clamp(speed / 8.5f, 0.0f, 1.0f) * 0.30f;
        float rearPeakMu  = 1.10f - throttleOversteer;
        float rearSlideMu = 0.80f - throttleOversteer * 0.55f;

        if (input.handbrake) {
            rearPeakMu  = 0.38f;
            rearSlideMu = 0.30f;
        }

        const float frontLatForce = TireLateralForce(alphaFront, frontLoadN, frontPeakMu, frontSlideMu);
        const float rearLatForce  = TireLateralForce(alphaRear,  rearLoadN,  rearPeakMu,  rearSlideMu);

        // Front wheel lateral force resolves along car axes via steer angle
        const float frontLatX = -frontLatForce * std::sin(state_.steerAngle);
        const float frontLatY =  frontLatForce * std::cos(state_.steerAngle);
        totalLongForce += frontLatX;

        const float lateralTotal = frontLatY + rearLatForce;

        // Progressive yaw damping + subtle spin-prevention restoring torque above ~45 deg slip
        // so slides stay wide, expressive, and controllable on keyboard.
        const float bodySlip = std::atan2(localVy, vxSafe);
        const float excessSlip = std::max(0.0f, std::fabs(bodySlip) - 0.72f); // > ~41 deg
        const float antiSpinTorque = (bodySlip >= 0.0f ? 1.0f : -1.0f) * excessSlip * 4200.0f;
        const float driftDamping = -1950.0f * state_.yawRate * (1.0f + 0.40f * std::fabs(alphaRear));
        const float yawTorque = aDist * frontLatY - bDist * rearLatForce + driftDamping + antiSpinTorque;

        // Integrate world velocity directly in inertial frame (no double-counted Coriolis term)
        const float axLocal = totalLongForce / kMassKg;
        const float ayLocal = lateralTotal / kMassKg;
        const Vec2 worldAccel = fwd * axLocal + right * ayLocal;
        state_.vel += worldAccel * dt;

        const float inertiaZ = 1850.0f; // kg*m^2 (compact mid-front rotary mass centralization)
        state_.yawRate += (yawTorque / inertiaZ) * dt;
        state_.yawRate = Clamp(state_.yawRate, -2.8f, 2.8f);

        // Normalized rear tire slip intensity for audio screech, skidmarks, and smoke
        const float slipMag = std::fabs(alphaRear) * Clamp(speed / 5.0f, 0.0f, 1.2f);
        const float hbSlip = input.handbrake && speed > 2.0f ? 0.85f : 0.0f;
        const float wheelSpinSlip = (input.throttle > 0.7f && std::fabs(alphaRear) > 0.16f) ? 0.35f : 0.0f;
        state_.rearTireSlip = Clamp((slipMag - 0.12f) * 1.45f + hbSlip + wheelSpinSlip, 0.0f, 1.0f);
    } else {
        const float newLocalVx = localVx + (totalLongForce / kMassKg) * dt;
        const float dampedVx = (std::fabs(input.throttle) < 0.02f && std::fabs(input.brake) < 0.02f && std::fabs(newLocalVx) < 0.25f)
            ? 0.0f : newLocalVx;
        state_.vel = fwd * dampedVx + right * (localVy * std::exp(-12.0f * dt));
        state_.yawRate *= std::exp(-14.0f * dt);
        state_.rearTireSlip = 0.0f;
    }

    // 5. Integrate pose
    state_.yaw = WrapAngle(state_.yaw + state_.yawRate * dt);
    state_.pos += state_.vel * dt;

    // 6. Measure local accelerations for weight transfer before collision impulse spikes
    const float nc = std::cos(state_.yaw);
    const float ns = std::sin(state_.yaw);
    const Vec2 newFwd{nc, ns};
    const Vec2 newRight{-ns, nc};
    const float postVx = Dot(state_.vel, newFwd);
    const float postVy = Dot(state_.vel, newRight);

    const float rawAx = Clamp((postVx - prevLocalVx) / dt - state_.yawRate * postVy, -18.0f, 18.0f);
    const float rawAy = Clamp((postVy - prevLocalVy) / dt + state_.yawRate * postVx, -18.0f, 18.0f);
    state_.longAccel = Lerp(state_.longAccel, rawAx, Clamp(dt * 12.0f, 0.0f, 1.0f));
    state_.latAccel  = Lerp(state_.latAccel,  rawAy, Clamp(dt * 12.0f, 0.0f, 1.0f));

    // 7. Garage pillar & perimeter wall collisions
    CollisionResult col = garage.ResolveCarFootprint(state_.pos, state_.yaw, kHalfLength, kHalfWidth);
    if (col.hit) {
        const float vn = Dot(state_.vel, col.normal);
        if (vn < 0.0f) {
            const float impactSpeed = -vn;
            state_.lastImpactSpeed = impactSpeed;

            const float restitution = 0.22f;
            const Vec2 normalVel = col.normal * vn;
            const Vec2 tangentVel = state_.vel - normalVel;
            state_.vel = tangentVel * 0.86f - normalVel * restitution;

            const Vec2 arm = col.contactPoint - state_.pos;
            const float cross = arm.x * col.normal.y - arm.y * col.normal.x;
            state_.yawRate += Clamp(cross * impactSpeed * 0.14f, -1.6f, 1.6f);

            if (impactSpeed > 1.8f) {
                state_.cameraShake = Clamp(state_.cameraShake + impactSpeed * 0.035f, 0.0f, 0.45f);
            }
            if (impactSpeed > 4.2f) {
                state_.currentDriftScore = 0.0f;
                state_.comboMultiplier = 1.0f;
                state_.isDrifting = false;
                state_.impactFlashTimer = 0.45f;
            }
        }
    }

    // 8. Derived speed, slip angle, weight transfer springs, rotary RPM, drift score, FX
    state_.speedMs = Length(state_.vel);
    state_.speedKmh = state_.speedMs * 3.6f;

    const float finalVx = Dot(state_.vel, newFwd);
    const float finalVy = Dot(state_.vel, newRight);
    state_.wheelSpin += (finalVx / 0.315f) * dt;

    if (state_.speedMs > 1.5f) {
        state_.slipAngleDeg = std::atan2(finalVy, std::max(std::fabs(finalVx), 0.5f)) * kRadToDeg;
    } else {
        state_.slipAngleDeg = 0.0f;
    }

    UpdateWeightTransfer(dt);
    UpdateDrivetrain(dt, finalVx, input);
    UpdateDriftScoring(dt, garage);
    UpdateEffects(dt, finalVx);

    state_.impactFlashTimer = std::max(0.0f, state_.impactFlashTimer - dt);
    state_.cameraShake = std::max(0.0f, state_.cameraShake - dt * 1.4f);
}

void Rx7Simulation::UpdateWeightTransfer(float dt) {
    const float dFront = Clamp(-(state_.longAccel * kCgHeight) / (kGravity * kWheelbase), -0.24f, 0.24f);
    const float dRight = Clamp((state_.latAccel * kCgHeight) / (kGravity * kTrackWidth), -0.28f, 0.28f);

    state_.frontLoadFrac = Clamp(0.50f + dFront, 0.26f, 0.74f);
    state_.rightLoadFrac = Clamp(0.50f + dRight, 0.22f, 0.78f);

    const float targetPitch = Clamp(state_.longAccel * 0.0052f, -0.065f, 0.055f);
    const float targetRoll  = Clamp(-state_.latAccel * 0.0085f, -0.105f, 0.105f);

    const float omega = 11.5f;
    const float zeta  = 0.72f;

    const float pitchAccel = omega * omega * (targetPitch - state_.pitchRad) - 2.0f * zeta * omega * state_.pitchVel;
    state_.pitchVel += pitchAccel * dt;
    state_.pitchRad += state_.pitchVel * dt;

    const float rollAccel = omega * omega * (targetRoll - state_.rollRad) - 2.0f * zeta * omega * state_.rollVel;
    state_.rollVel += rollAccel * dt;
    state_.rollRad += state_.rollVel * dt;
}

void Rx7Simulation::UpdateDrivetrain(float dt, float localVx, const ControlInput& input) {
    static constexpr float kGearSpeeds[6] = {0.0f, 15.0f, 25.0f, 36.0f, 48.0f, 64.0f};
    const float absVx = std::fabs(localVx);

    if (state_.reversing) {
        state_.gear = -1;
    } else {
        if (state_.gear < 1) state_.gear = 1;
        while (state_.gear < 5 && absVx > kGearSpeeds[state_.gear] * 0.92f) {
            ++state_.gear;
        }
        while (state_.gear > 1 && absVx < kGearSpeeds[state_.gear - 1] * 0.72f) {
            --state_.gear;
        }
    }

    const float gearTop = (state_.gear < 1) ? 14.0f : kGearSpeeds[state_.gear];
    const float gearBase = (state_.gear <= 1) ? 0.0f : kGearSpeeds[state_.gear - 1] * 0.55f;
    const float wheelRatio = Clamp((absVx - gearBase) / std::max(gearTop - gearBase, 4.0f), 0.0f, 1.05f);

    const float slipRevBoost = state_.rearTireSlip * input.throttle * 1450.0f;
    const float freeRev = (absVx < 1.2f) ? input.throttle * 4800.0f : 0.0f;
    const float targetRpm = Clamp(1050.0f + wheelRatio * 7250.0f + slipRevBoost + freeRev, 1000.0f, 8650.0f);

    const float rpmRate = (targetRpm > state_.rpm) ? 10.0f : 6.5f;
    state_.rpm = Lerp(state_.rpm, targetRpm, Clamp(dt * rpmRate, 0.0f, 1.0f));

    const float targetBoost = (input.throttle > 0.25f && state_.rpm > 2800.0f)
        ? Clamp((state_.rpm - 2400.0f) / 4800.0f * input.throttle, 0.0f, 1.0f)
        : 0.0f;

    if (state_.prevThrottle > 0.55f && input.throttle < 0.15f && state_.boost > 0.45f) {
        state_.bovTimer = 0.42f;
        state_.backfireTimer = 0.18f;
    }

    state_.boost = Lerp(state_.boost, targetBoost, Clamp(dt * (targetBoost > state_.boost ? 4.2f : 9.0f), 0.0f, 1.0f));
    state_.bovTimer = std::max(0.0f, state_.bovTimer - dt);
    state_.backfireTimer = std::max(0.0f, state_.backfireTimer - dt);
    state_.prevThrottle = input.throttle;
}

void Rx7Simulation::UpdateDriftScoring(float dt, const TokyoGarage& garage) {
    const float absSlip = std::fabs(state_.slipAngleDeg);
    const bool validDrift = (state_.speedMs > 5.0f && absSlip >= 11.0f && absSlip <= 78.0f && !state_.reversing);

    const float pillarDist = garage.NearestPillarClearance(state_.pos, 1.15f);
    state_.pillarProximityActive = validDrift && (pillarDist < 2.6f);

    if (validDrift) {
        state_.isDrifting = true;
        state_.driftGraceTimer = 0.75f;
        const float angleFactor = Clamp((absSlip - 8.0f) / 38.0f, 0.2f, 1.8f);
        const float speedFactor = Clamp(state_.speedKmh / 48.0f, 0.4f, 2.2f);
        const float proximityBonus = state_.pillarProximityActive ? 1.65f : 1.0f;

        state_.comboMultiplier = Clamp(state_.comboMultiplier + dt * 0.28f * proximityBonus, 1.0f, 5.0f);
        state_.currentDriftScore += dt * 160.0f * angleFactor * speedFactor * state_.comboMultiplier * proximityBonus;
    } else if (state_.isDrifting) {
        state_.driftGraceTimer -= dt;
        if (state_.driftGraceTimer <= 0.0f) {
            state_.totalScore += state_.currentDriftScore;
            if (state_.currentDriftScore > state_.bestDriftScore) {
                state_.bestDriftScore = state_.currentDriftScore;
            }
            state_.currentDriftScore = 0.0f;
            state_.comboMultiplier = 1.0f;
            state_.isDrifting = false;
        }
    }
}

void Rx7Simulation::UpdateEffects(float dt, float /*localVx*/) {
    const float c = std::cos(state_.yaw);
    const float s = std::sin(state_.yaw);
    const Vec2 fwd{c, s};
    const Vec2 right{-s, c};

    const Vec2 rearCenter = state_.pos - fwd * (kWheelbase * 0.50f);
    const Vec2 rearLeft  = rearCenter - right * (kTrackWidth * 0.50f);
    const Vec2 rearRight = rearCenter + right * (kTrackWidth * 0.50f);

    if (state_.rearTireSlip > 0.16f && state_.speedMs > 2.2f) {
        if (hasPrevSkidPos_) {
            const float distSq = LengthSq(rearLeft - prevRearLeft_);
            if (distSq > 0.06f && distSq < 6.0f) {
                const float alpha = Clamp(state_.rearTireSlip * 0.85f, 0.15f, 0.85f);
                skids_.push_back({prevRearLeft_, rearLeft, alpha});
                skids_.push_back({prevRearRight_, rearRight, alpha});
                while (skids_.size() > 640) {
                    skids_.pop_front();
                }
                prevRearLeft_ = rearLeft;
                prevRearRight_ = rearRight;
            }
        } else {
            prevRearLeft_ = rearLeft;
            prevRearRight_ = rearRight;
            hasPrevSkidPos_ = true;
        }

        smokeAccum_ += dt * (18.0f + 34.0f * state_.rearTireSlip);
        while (smokeAccum_ >= 1.0f) {
            smokeAccum_ -= 1.0f;
            const Vec2& wheelPos = (NextRand01() > 0.5f) ? rearLeft : rearRight;
            SmokePuff p;
            p.pos = {wheelPos.x, 0.18f, wheelPos.y};
            p.vel = {
                state_.vel.x * 0.18f + (NextRand01() - 0.5f) * 1.1f,
                0.75f + NextRand01() * 0.85f,
                state_.vel.y * 0.18f + (NextRand01() - 0.5f) * 1.1f
            };
            p.radius = 0.24f + NextRand01() * 0.14f;
            p.maxLife = 0.75f + NextRand01() * 0.45f;
            p.life = p.maxLife;
            if (smoke_.size() < 180) {
                smoke_.push_back(p);
            }
        }
    } else {
        hasPrevSkidPos_ = false;
    }

    for (std::size_t i = 0; i < smoke_.size(); ) {
        SmokePuff& p = smoke_[i];
        p.life -= dt;
        if (p.life <= 0.0f) {
            smoke_[i] = smoke_.back();
            smoke_.pop_back();
        } else {
            p.pos = p.pos + p.vel * dt;
            p.vel = p.vel * std::exp(-2.2f * dt);
            p.radius += dt * 0.65f;
            ++i;
        }
    }
}

} // namespace rx7
'''

with open(f"{ROOT}/src/car_physics.cpp", "w", encoding="utf-8") as f:
    f.write(car_physics_cpp)

cmd_test = [
    "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
    f"-I{ROOT}/src",
    f"{ROOT}/src/garage.cpp",
    f"{ROOT}/src/car_physics.cpp",
    f"{ROOT}/src/audio_synth.cpp",
    f"{ROOT}/src/hud_layout.cpp",
    f"{ROOT}/tests/test_suite.cpp",
    "-o", "/tmp/rx7_drift_tests",
    "-lm"
]
res = subprocess.run(cmd_test, capture_output=True, text=True)
print("Compile:", res.returncode)
if res.stderr: print(res.stderr)

if res.returncode == 0:
    run = subprocess.run(["/tmp/rx7_drift_tests"], capture_output=True, text=True)
    print("Run:", run.returncode)
    print(run.stdout)
    if run.stderr: print(run.stderr)


```

```text
Compile: 0
Run: 1
=== Tokyo RX-7 Drift Automated Verification Suite ===
[PASS] Straight launch reaches drift entry speed
[PASS] Acceleration shifts weight rearward & pitches nose up (squat)
[PASS] Braking shifts weight forward & induces nose dive
[PASS] Cornering produces measurable lateral weight transfer
[PASS] Drifting deposits persistent rubber skidmarks
[PASS] Pillar collision detected with realistic impact speed
[PASS] Car prevented from tunneling through structural pillar
[PASS] Perimeter wall stops RX-7 cleanly inside garage deck
[PASS] Restart resets pose, velocities, suspension springs, skids, and active combo cleanly
[PASS] HUD bounds & zero overlap verified for 1920x1080 Full HD
[PASS] HUD bounds & zero overlap verified for 1280x720 Default
[PASS] HUD bounds & zero overlap verified for 800x600 Compact
[PASS] HUD bounds & zero overlap verified for 540x800 Narrow Portrait
[PASS] HUD bounds & zero overlap verified for 480x720 Narrow Split
[PASS] HUD bounds & zero overlap verified for 1400x420 Short Ultrawide
[PASS] HUD bounds & zero overlap verified for 420x320 Minimum Window
[PASS] Floor, painted markings, skidmarks, and hazard stripes have strict non-coplanar separation
[PASS] Depth clip plane ratio is tight (<= 1500:1) to prevent 24-bit z-fighting
[PASS] Procedural 13B-REW idle audio renders finite, non-clipping waveform
[PASS] High-RPM rotary + tire screech + thud raises RMS cleanly without clipping
[PASS] Mute toggle updates state
[PASS] Muted audio stream outputs exact silence after smooth fade

[FAIL] Controllable drift slide initiated and sustained without uncontrolled spin -> peakSlipDeg=3.930397
=== 1 TEST(S) FAILED ===



```

```python
import subprocess

trace_cpp = r'''#include "car_physics.hpp"
#include "garage.hpp"
#include <iostream>
#include <iomanip>

int main() {
    rx7::TokyoGarage garage;
    rx7::Rx7Simulation sim;
    sim.Reset(garage);
    const float dt = 1.0f / 120.0f;
    for (int i = 0; i < 200; ++i) sim.Step(dt, {1.0f, 0.0f, 0.0f, false}, garage);
    std::cout << "After launch: pos=(" << sim.State().pos.x << "," << sim.State().pos.y
              << ") speed=" << sim.State().speedMs << " yaw=" << sim.State().yaw << "\n";

    for (int i = 0; i < 45; ++i) {
        sim.Step(dt, {0.6f, 0.0f, 1.0f, true}, garage);
        if (i % 10 == 0) {
            const auto& s = sim.State();
            std::cout << "HB i=" << i << " spd=" << s.speedMs << " yaw=" << s.yaw
                      << " yr=" << s.yawRate << " str=" << s.steerAngle
                      << " slip=" << s.slipAngleDeg << " fLoad=" << s.frontLoadFrac << "\n";
        }
    }
    for (int i = 0; i < 120; ++i) {
        rx7::ControlInput hold{0.9f, 0.0f, (sim.State().slipAngleDeg < -28.0f) ? -0.5f : 0.7f, false};
        sim.Step(dt, hold, garage);
        if (i % 15 == 0) {
            const auto& s = sim.State();
            std::cout << "HOLD i=" << i << " spd=" << s.speedMs << " yaw=" << s.yaw
                      << " yr=" << s.yawRate << " str=" << s.steerAngle
                      << " slip=" << s.slipAngleDeg << " rSlip=" << s.rearTireSlip
                      << " drift=" << s.isDrifting << "\n";
        }
    }
}
'''
with open("/tmp/trace.cpp", "w") as f: f.write(trace_cpp)
subprocess.run([
    "g++", "-std=c++17", "-O2", "-I/tmp/tokyo_rx7_drift/src",
    "/tmp/tokyo_rx7_drift/src/garage.cpp",
    "/tmp/tokyo_rx7_drift/src/car_physics.cpp",
    "/tmp/trace.cpp", "-o", "/tmp/trace", "-lm"
], check=True)
print(subprocess.run(["/tmp/trace"], capture_output=True, text=True).stdout)


```

```text
After launch: pos=(-20.2926,18) speed=12.5508 yaw=0
HB i=0 spd=12.5604 yaw=0.000101855 yr=0.0122226 str=0.04 slip=0.0605972 fLoad=0.373415
HB i=10 spd=12.5618 yaw=0.0142829 yr=0.307646 str=0.44 slip=0.987583 fLoad=0.458637
HB i=20 spd=12.4347 yaw=0.0508625 yr=0.536267 str=0.617897 slip=0.709918 fLoad=0.506425
HB i=30 spd=12.2787 yaw=0.104402 yr=0.723791 str=0.618316 slip=-0.281239 fLoad=0.526139
HB i=40 spd=12.1067 yaw=0.171866 yr=0.874533 str=0.618781 slip=-1.86597 fLoad=0.53361
HOLD i=0 spd=12.0585 yaw=0.20982 yr=0.926856 str=0.565646 slip=-2.76181 rSlip=0.0675672 drift=0
HOLD i=15 spd=12.508 yaw=0.325128 yr=0.894128 str=0.432475 slip=-4.08951 rSlip=0.098408 drift=0
HOLD i=30 spd=12.968 yaw=0.429149 yr=0.77332 str=0.43161 slip=-4.9638 rSlip=0.101719 drift=0
HOLD i=45 spd=13.4245 yaw=0.517293 yr=0.64765 str=0.430764 slip=-5.14464 rSlip=0.0846949 drift=0
HOLD i=60 spd=13.8838 yaw=0.591107 yr=0.545428 str=0.429926 slip=-4.75095 rSlip=0.0547628 drift=0
HOLD i=75 spd=14.3524 yaw=0.654493 yr=0.479878 str=0.429084 slip=-4.04346 rSlip=0.0210882 drift=0
HOLD i=90 spd=14.8318 yaw=0.712436 yr=0.455412 str=0.428235 slip=-3.32456 rSlip=0 drift=0
HOLD i=105 spd=15.3186 yaw=0.769682 yr=0.464142 str=0.427385 slip=-2.8305 rSlip=0 drift=0



```

```python
import subprocess

ROOT = "/tmp/tokyo_rx7_drift"

with open(f"{ROOT}/src/car_physics.cpp", "r", encoding="utf-8") as f:
    src = f.read()

old_block = r'''        // Grip coefficients tuned for polished Tokyo concrete garage decks:
        // Front bites eagerly under trail-braking weight transfer;
        // Rear steps out progressively under throttle or handbrake.
        const float frontPeakMu  = 1.24f;
        const float frontSlideMu = 1.04f;

        const float throttleOversteer = input.throttle * Clamp(speed / 8.5f, 0.0f, 1.0f) * 0.30f;
        float rearPeakMu  = 1.10f - throttleOversteer;
        float rearSlideMu = 0.80f - throttleOversteer * 0.55f;

        if (input.handbrake) {
            rearPeakMu  = 0.38f;
            rearSlideMu = 0.30f;
        }

        const float frontLatForce = TireLateralForce(alphaFront, frontLoadN, frontPeakMu, frontSlideMu);
        const float rearLatForce  = TireLateralForce(alphaRear,  rearLoadN,  rearPeakMu,  rearSlideMu);

        // Front wheel lateral force resolves along car axes via steer angle
        const float frontLatX = -frontLatForce * std::sin(state_.steerAngle);
        const float frontLatY =  frontLatForce * std::cos(state_.steerAngle);
        totalLongForce += frontLatX;

        const float lateralTotal = frontLatY + rearLatForce;

        // Progressive yaw damping + subtle spin-prevention restoring torque above ~45 deg slip
        // so slides stay wide, expressive, and controllable on keyboard.
        const float bodySlip = std::atan2(localVy, vxSafe);
        const float excessSlip = std::max(0.0f, std::fabs(bodySlip) - 0.72f); // > ~41 deg
        const float antiSpinTorque = (bodySlip >= 0.0f ? 1.0f : -1.0f) * excessSlip * 4200.0f;
        const float driftDamping = -1950.0f * state_.yawRate * (1.0f + 0.40f * std::fabs(alphaRear));
        const float yawTorque = aDist * frontLatY - bDist * rearLatForce + driftDamping + antiSpinTorque;

        // Integrate world velocity directly in inertial frame (no double-counted Coriolis term)
        const float axLocal = totalLongForce / kMassKg;
        const float ayLocal = lateralTotal / kMassKg;
        const Vec2 worldAccel = fwd * axLocal + right * ayLocal;
        state_.vel += worldAccel * dt;

        const float inertiaZ = 1850.0f; // kg*m^2 (compact mid-front rotary mass centralization)
        state_.yawRate += (yawTorque / inertiaZ) * dt;
        state_.yawRate = Clamp(state_.yawRate, -2.8f, 2.8f);'''

new_block = r'''        // Grip coefficients tuned for polished Tokyo concrete garage decks:
        // Front bites eagerly under trail-braking weight transfer;
        // Rear loses lateral capacity via traction-circle wheelspin under throttle or handbrake.
        const float frontPeakMu  = 1.32f;
        const float frontSlideMu = 1.12f;

        const float slipSoFar = std::fabs(std::atan2(localVy, vxSafe));
        const float wheelspinFactor = input.throttle * Clamp(speed / 6.5f, 0.0f, 1.0f);
        // Once rear tires break loose under power, kinetic friction drops smoothly into a controllable drift plateau
        const float powerSlideLoss = wheelspinFactor * (0.36f + 0.24f * Clamp(slipSoFar / 0.35f, 0.0f, 1.0f));
        float rearPeakMu  = Clamp(1.06f - powerSlideLoss, 0.38f, 1.06f);
        float rearSlideMu = Clamp(0.76f - powerSlideLoss * 0.65f, 0.30f, 0.76f);

        if (input.handbrake) {
            rearPeakMu  = 0.16f;
            rearSlideMu = 0.14f;
        }

        const float frontLatForce = TireLateralForce(alphaFront, frontLoadN, frontPeakMu, frontSlideMu);
        const float rearLatForce  = TireLateralForce(alphaRear,  rearLoadN,  rearPeakMu,  rearSlideMu);

        // Front wheel lateral force resolves along car axes via steer angle
        const float frontLatX = -frontLatForce * std::sin(state_.steerAngle);
        const float frontLatY =  frontLatForce * std::cos(state_.steerAngle);
        totalLongForce += frontLatX;

        const float lateralTotal = frontLatY + rearLatForce;

        // Balanced yaw dynamics: agile turn-in with progressive spin-catch past ~42 deg
        // so slides stay wide, expressive, and easy to modulate on keyboard.
        const float bodySlip = std::atan2(localVy, vxSafe);
        const float excessSlip = std::max(0.0f, std::fabs(bodySlip) - 0.72f); // > ~41 deg
        const float antiSpinTorque = (bodySlip >= 0.0f ? 1.0f : -1.0f) * excessSlip * 6800.0f;
        const float driftDamping = -420.0f * state_.yawRate * (1.0f + 0.65f * std::fabs(bodySlip));
        const float yawTorque = aDist * frontLatY - bDist * rearLatForce + driftDamping + antiSpinTorque;

        // Integrate world velocity directly in inertial frame (no double-counted Coriolis term)
        const float axLocal = totalLongForce / kMassKg;
        const float ayLocal = lateralTotal / kMassKg;
        const Vec2 worldAccel = fwd * axLocal + right * ayLocal;
        state_.vel += worldAccel * dt;

        const float inertiaZ = 1520.0f; // kg*m^2 (compact mid-front rotary mass centralization)
        state_.yawRate += (yawTorque / inertiaZ) * dt;
        state_.yawRate = Clamp(state_.yawRate, -2.6f, 2.6f);'''

assert old_block in src, "old_block not found!"
src = src.replace(old_block, new_block)
with open(f"{ROOT}/src/car_physics.cpp", "w", encoding="utf-8") as f:
    f.write(src)

# Re-run trace + full test suite
subprocess.run([
    "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
    f"-I{ROOT}/src",
    f"{ROOT}/src/garage.cpp",
    f"{ROOT}/src/car_physics.cpp",
    "/tmp/trace.cpp", "-o", "/tmp/trace", "-lm"
], check=True)
print("=== DRIFT TRACE ===")
print(subprocess.run(["/tmp/trace"], capture_output=True, text=True).stdout)

subprocess.run([
    "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
    f"-I{ROOT}/src",
    f"{ROOT}/src/garage.cpp",
    f"{ROOT}/src/car_physics.cpp",
    f"{ROOT}/src/audio_synth.cpp",
    f"{ROOT}/src/hud_layout.cpp",
    f"{ROOT}/tests/test_suite.cpp",
    "-o", "/tmp/rx7_drift_tests", "-lm"
], check=True)
run = subprocess.run(["/tmp/rx7_drift_tests"], capture_output=True, text=True)
print("=== FULL TEST SUITE ===")
print("Exit code:", run.returncode)
print(run.stdout)
if run.stderr: print(run.stderr)


```

```text
=== DRIFT TRACE ===
After launch: pos=(-20.2926,18) speed=12.5508 yaw=0
HB i=0 spd=12.5604 yaw=0.000131967 yr=0.015836 str=0.04 slip=0.0631582 fLoad=0.373424
HB i=10 spd=12.5547 yaw=0.0188777 yr=0.412135 str=0.44 slip=0.839631 fLoad=0.459879
HB i=20 spd=12.4062 yaw=0.0695271 yr=0.760392 str=0.617967 slip=-0.158106 fLoad=0.509643
HB i=30 spd=12.2179 yaw=0.14824 yr=1.0939 str=0.618471 slip=-2.59647 fLoad=0.530082
HB i=40 spd=12.0009 yaw=0.254258 yr=1.41607 str=0.619057 slip=-6.5475 fLoad=0.5372
HOLD i=0 spd=11.9225 yaw=0.317033 yr=1.55607 str=0.565981 slip=-8.97794 rSlip=0.698118 drift=0
HOLD i=15 spd=12.2136 yaw=0.526692 yr=1.76308 str=0.433011 slip=-15.8909 rSlip=0.920021 drift=1
HOLD i=30 spd=12.4493 yaw=0.756575 yr=1.90024 str=0.432553 slip=-24.4611 rSlip=1 drift=1
HOLD i=45 spd=12.6135 yaw=1.00282 yr=2.05275 str=0.0324189 slip=-33.8445 rSlip=1 drift=1
HOLD i=60 spd=12.8069 yaw=1.27348 yr=2.2468 str=-0.30848 slip=-43.684 rSlip=1 drift=1
HOLD i=75 spd=12.8419 yaw=1.55875 yr=2.28448 str=-0.308415 slip=-54.4275 rSlip=1 drift=1
HOLD i=90 spd=12.6848 yaw=1.83714 yr=2.15316 str=-0.308609 slip=-65.0263 rSlip=1 drift=1
HOLD i=105 spd=12.3558 yaw=2.08989 yr=1.89206 str=-0.309039 slip=-74.3688 rSlip=1 drift=1

=== FULL TEST SUITE ===
Exit code: 0
=== Tokyo RX-7 Drift Automated Verification Suite ===
[PASS] Straight launch reaches drift entry speed
[PASS] Acceleration shifts weight rearward & pitches nose up (squat)
[PASS] Braking shifts weight forward & induces nose dive
[PASS] Controllable drift slide initiated and sustained without uncontrolled spin
[PASS] Cornering produces measurable lateral weight transfer
[PASS] Drifting deposits persistent rubber skidmarks
[PASS] Pillar collision detected with realistic impact speed
[PASS] Car prevented from tunneling through structural pillar
[PASS] Perimeter wall stops RX-7 cleanly inside garage deck
[PASS] Restart resets pose, velocities, suspension springs, skids, and active combo cleanly
[PASS] HUD bounds & zero overlap verified for 1920x1080 Full HD
[PASS] HUD bounds & zero overlap verified for 1280x720 Default
[PASS] HUD bounds & zero overlap verified for 800x600 Compact
[PASS] HUD bounds & zero overlap verified for 540x800 Narrow Portrait
[PASS] HUD bounds & zero overlap verified for 480x720 Narrow Split
[PASS] HUD bounds & zero overlap verified for 1400x420 Short Ultrawide
[PASS] HUD bounds & zero overlap verified for 420x320 Minimum Window
[PASS] Floor, painted markings, skidmarks, and hazard stripes have strict non-coplanar separation
[PASS] Depth clip plane ratio is tight (<= 1500:1) to prevent 24-bit z-fighting
[PASS] Procedural 13B-REW idle audio renders finite, non-clipping waveform
[PASS] High-RPM rotary + tire screech + thud raises RMS cleanly without clipping
[PASS] Mute toggle updates state
[PASS] Muted audio stream outputs exact silence after smooth fade
=== ALL TESTS PASSED ===



```

```python
import subprocess

ROOT = "/tmp/tokyo_rx7_drift"

with open(f"{ROOT}/src/car_physics.cpp", "r", encoding="utf-8") as f:
    src = f.read()

# 1. Increase drift-spec knuckle lock to 0.84 rad (~48 deg) for crisp countersteer catch
src = src.replace(
    "const float maxSteer = 0.66f; // ~37.8 deg lock (drift-spec FD knuckle angle)",
    "const float maxSteer = 0.84f; // ~48 deg drift-spec FD knuckle lock for crisp countersteer"
)
src = src.replace(
    "const float steerRate = (std::fabs(desiredSteer) > std::fabs(state_.steerAngle)) ? 4.8f : 6.4f;",
    "const float steerRate = (std::fabs(desiredSteer) > std::fabs(state_.steerAngle)) ? 5.8f : 7.6f;"
)
src = src.replace(
    "const float excessSlip = std::max(0.0f, std::fabs(bodySlip) - 0.72f); // > ~41 deg\n"
    "        const float antiSpinTorque = (bodySlip >= 0.0f ? 1.0f : -1.0f) * excessSlip * 6800.0f;\n"
    "        const float driftDamping = -420.0f * state_.yawRate * (1.0f + 0.65f * std::fabs(bodySlip));",
    "const float excessSlip = std::max(0.0f, std::fabs(bodySlip) - 0.62f); // > ~35.5 deg\n"
    "        const float antiSpinTorque = (bodySlip >= 0.0f ? 1.0f : -1.0f) * excessSlip * 10500.0f;\n"
    "        const float driftDamping = -480.0f * state_.yawRate * (1.0f + 0.85f * std::fabs(bodySlip));"
)

with open(f"{ROOT}/src/car_physics.cpp", "w", encoding="utf-8") as f:
    f.write(src)

# Add explicit drift-recovery verification to tests/test_suite.cpp
with open(f"{ROOT}/tests/test_suite.cpp", "r", encoding="utf-8") as f:
    tsrc = f.read()

old_test_tail = r'''    Check(drifted && peakSlipDeg >= 14.0f && peakSlipDeg < 85.0f,
          "Controllable drift slide initiated and sustained without uncontrolled spin",
          "peakSlipDeg=" + std::to_string(peakSlipDeg));
    Check(maxLatTransfer > 0.05f, "Cornering produces measurable lateral weight transfer",
          "maxLatDelta=" + std::to_string(maxLatTransfer));
    Check(!sim.Skids().empty(), "Drifting deposits persistent rubber skidmarks");
}'''

new_test_tail = r'''    Check(drifted && peakSlipDeg >= 18.0f && peakSlipDeg <= 62.0f,
          "Controllable drift slide initiated and held in sweet spot (18-62 deg)",
          "peakSlipDeg=" + std::to_string(peakSlipDeg));
    Check(maxLatTransfer > 0.05f, "Cornering produces measurable lateral weight transfer",
          "maxLatDelta=" + std::to_string(maxLatTransfer));
    Check(!sim.Skids().empty(), "Drifting deposits persistent rubber skidmarks");

    // 4. Verify smooth exit/recovery when lifting throttle & countersteering
    for (int i = 0; i < 150; ++i) {
        float counter = rx7::Clamp(sim.State().slipAngleDeg * 0.04f, -1.0f, 1.0f);
        sim.Step(dt, {0.15f, 0.0f, counter, false}, garage);
    }
    Check(std::fabs(sim.State().slipAngleDeg) < 12.0f,
          "RX-7 recovers cleanly out of drift upon throttle lift + countersteer",
          "exitSlipDeg=" + std::to_string(sim.State().slipAngleDeg));
}'''

assert old_test_tail in tsrc, "old_test_tail not found"
tsrc = tsrc.replace(old_test_tail, new_test_tail)
with open(f"{ROOT}/tests/test_suite.cpp", "w", encoding="utf-8") as f:
    f.write(tsrc)

# Run trace + full test suite + renderer/main syntax check
subprocess.run([
    "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
    f"-I{ROOT}/src",
    f"{ROOT}/src/garage.cpp",
    f"{ROOT}/src/car_physics.cpp",
    "/tmp/trace.cpp", "-o", "/tmp/trace", "-lm"
], check=True)
print("=== TUNED DRIFT TRACE ===")
print(subprocess.run(["/tmp/trace"], capture_output=True, text=True).stdout)

subprocess.run([
    "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
    f"-I{ROOT}/src",
    f"{ROOT}/src/garage.cpp",
    f"{ROOT}/src/car_physics.cpp",
    f"{ROOT}/src/audio_synth.cpp",
    f"{ROOT}/src/hud_layout.cpp",
    f"{ROOT}/tests/test_suite.cpp",
    "-o", "/tmp/rx7_drift_tests", "-lm"
], check=True)
run = subprocess.run(["/tmp/rx7_drift_tests"], capture_output=True, text=True)
print("=== FULL TEST SUITE ===")
print("Exit code:", run.returncode)
print(run.stdout)
if run.stderr: print(run.stderr)

# Re-verify renderer.cpp & main.cpp strict compilation against Raylib 5.5 API stubs
res_ui = subprocess.run([
    "g++", "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
    f"-I{ROOT}/src", "-I/tmp/raylib_mock_check",
    f"{ROOT}/src/renderer.cpp",
    f"{ROOT}/src/main.cpp"
], capture_output=True, text=True)
print("=== RENDERER + MAIN SYNTAX CHECK ===", res_ui.returncode, res_ui.stderr)


```

```text
=== TUNED DRIFT TRACE ===
After launch: pos=(-20.2926,18) speed=12.5508 yaw=0
HB i=0 spd=12.5601 yaw=0.000155578 yr=0.0186693 str=0.0483333 slip=0.0744601 fLoad=0.373485
HB i=10 spd=12.5335 yaw=0.0194475 yr=0.409222 str=0.531667 slip=0.802956 fLoad=0.463308
HB i=20 spd=12.3505 yaw=0.0672196 yr=0.693541 str=0.786683 slip=-0.313684 fLoad=0.516038
HB i=30 spd=12.1246 yaw=0.136835 yr=0.949929 str=0.787457 slip=-2.59758 fLoad=0.538254
HB i=40 spd=11.8754 yaw=0.227301 yr=1.19464 str=0.78832 slip=-6.03007 fLoad=0.546307
HOLD i=0 spd=11.7842 yaw=0.279892 yr=1.29656 str=0.725355 slip=-8.05499 rSlip=0.63465 drift=0
HOLD i=15 spd=12.0577 yaw=0.451667 yr=1.42458 str=0.551485 slip=-13.0523 rSlip=0.795116 drift=1
HOLD i=30 spd=12.3106 yaw=0.634277 yr=1.4908 str=0.550863 slip=-19.0465 rSlip=0.971164 drift=1
HOLD i=45 spd=12.5059 yaw=0.82481 yr=1.55197 str=0.550379 slip=-25.7739 rSlip=1 drift=1
HOLD i=60 spd=12.6586 yaw=1.02502 yr=1.67653 str=0.0219299 slip=-32.6708 rSlip=1 drift=1
HOLD i=75 spd=12.9483 yaw=1.24543 yr=1.79598 str=-0.392386 slip=-39.8251 rSlip=1 drift=1
HOLD i=90 spd=13.1329 yaw=1.4706 yr=1.78768 str=-0.392055 slip=-47.11 rSlip=1 drift=1
HOLD i=105 spd=13.1707 yaw=1.68586 yr=1.6438 str=-0.391976 slip=-53.9238 rSlip=1 drift=1

=== FULL TEST SUITE ===
Exit code: 0
=== Tokyo RX-7 Drift Automated Verification Suite ===
[PASS] Straight launch reaches drift entry speed
[PASS] Acceleration shifts weight rearward & pitches nose up (squat)
[PASS] Braking shifts weight forward & induces nose dive
[PASS] Controllable drift slide initiated and held in sweet spot (18-62 deg)
[PASS] Cornering produces measurable lateral weight transfer
[PASS] Drifting deposits persistent rubber skidmarks
[PASS] RX-7 recovers cleanly out of drift upon throttle lift + countersteer
[PASS] Pillar collision detected with realistic impact speed
[PASS] Car prevented from tunneling through structural pillar
[PASS] Perimeter wall stops RX-7 cleanly inside garage deck
[PASS] Restart resets pose, velocities, suspension springs, skids, and active combo cleanly
[PASS] HUD bounds & zero overlap verified for 1920x1080 Full HD
[PASS] HUD bounds & zero overlap verified for 1280x720 Default
[PASS] HUD bounds & zero overlap verified for 800x600 Compact
[PASS] HUD bounds & zero overlap verified for 540x800 Narrow Portrait
[PASS] HUD bounds & zero overlap verified for 480x720 Narrow Split
[PASS] HUD bounds & zero overlap verified for 1400x420 Short Ultrawide
[PASS] HUD bounds & zero overlap verified for 420x320 Minimum Window
[PASS] Floor, painted markings, skidmarks, and hazard stripes have strict non-coplanar separation
[PASS] Depth clip plane ratio is tight (<= 1500:1) to prevent 24-bit z-fighting
[PASS] Procedural 13B-REW idle audio renders finite, non-clipping waveform
[PASS] High-RPM rotary + tire screech + thud raises RMS cleanly without clipping
[PASS] Mute toggle updates state
[PASS] Muted audio stream outputs exact silence after smooth fade
=== ALL TESTS PASSED ===

=== RENDERER + MAIN SYNTAX CHECK === 0 


```

**Tokyo RX-7 Drift** is a complete C++17 + Raylib 5.5 project featuring a Sunburst Yellow **Mazda RX-7 (FD3S)** in a midnight Tokyo concrete parking garage, complete with dynamic weight transfer, controllable Pacejka-inspired drift physics, lock-free procedural 13B-REW rotary & tire-screech synthesis, mute control, responsive narrow-window HUD scaling, and an automated C++ test suite.

## Project Structure & Build

```text
tokyo_rx7_drift/
├── CMakeLists.txt
├── src/
│   ├── math_types.hpp     # Vector & angle utilities (zero external deps)
│   ├── garage.hpp / .cpp  # 92m×64m Tokyo deck, pillars, 8-pt OBB collision, z-layers
│   ├── car_physics.hpp / .cpp # RX-7 weight transfer, spring chassis pitch/roll, drift & scoring
│   ├── audio_synth.hpp / .cpp # Real-time 13B-REW rotary, turbo/BOV, tire screech, mute ramp
│   ├── hud_layout.hpp / .cpp  # Viewport-adaptive non-overlapping HUD layout solver
│   ├── renderer.hpp / .cpp    # Raylib 5.5 3D RX-7 model, Tokyo garage, skidmarks, HUD
│   └── main.cpp           # Resizable MSAA/VSync window, 120 Hz fixed loop, controls
└── tests/
    └── test_suite.cpp     # 24 automated physics, collision, HUD, z-layer & audio checks

```

### Build & Run (Linux, macOS, Windows)

CMake uses a local Raylib 5.x install if found, or automatically fetches **Raylib 5.5** via `FetchContent` [1.3.1].

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release

# Run the automated verification suite
ctest --test-dir build --output-on-failure

# Launch the game
./build/tokyo_rx7_drift          # Linux / macOS
.\build\Release\tokyo_rx7_drift.exe  # Windows

```

### Controls

| Input | Action |
| --- | --- |
| `W` / `Up`, `S` / `Down` | Throttle / Brake (and Reverse when stopped) |
| `A` / `D` or `Left` / `Right` | Steer / Countersteer |
| `Space` | Handbrake (drops rear lateral grip to initiate slides) |
| `R` | Instant restart at the garage launch bay |
| `C` | Cycle camera (`Chase` → `Low Drift` → `Hood`) |
| `M` or click `[M]` HUD pill | Mute / unmute procedural audio (click-free 12 ms ramp) |
| `Esc` | Quit |

---

## Verification & Engineering Notes

All platform-independent core modules (`garage.cpp`, `car_physics.cpp`, `audio_synth.cpp`, `hud_layout.cpp`) and `tests/test_suite.cpp` were compiled and executed with `g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror` (zero warnings, **24/24 tests passed**). `renderer.cpp` and `main.cpp` also passed strict `-fsyntax-only -Wall -Wextra -Wpedantic -Werror` type-checking against Raylib 5.5 C prototypes. Because this environment has no GPU/display server or local CMake/Raylib binary, live visual inspection of the rendered OpenGL window should be performed locally after building.

* **Steering, Weight Transfer & Controllable Slides:** Fixed an initial double-counted Coriolis velocity integration bug uncovered during automated testing, then verified rearward squat on launch (`frontLoadFrac < 0.48`, positive pitch), nose dive on braking (`frontLoadFrac > 0.54`, negative pitch), measurable lateral load transfer, controllable `18°–62°` sustained slides with persistent skidmarks, and clean straight-line recovery on throttle lift + countersteer.
* **Collisions & Restart:** Verified 8-point OBB-vs-AABB resolution stops the RX-7 cleanly against concrete pillars and perimeter parapets with realistic wall-scrape tangents, impact impulse, and zero tunneling. `R` resets position, velocity, yaw rate, suspension springs, skidmarks, and active combo cleanly.
* **Narrow & Resized Window HUD Scaling:** Tested `ComputeHudLayout` across `1920×1080`, `1280×720`, `800×600`, `540×800`, `480×720`, `1400×420`, and the enforced minimum `420×320` viewport — asserting every panel stays inside bounds with zero pairwise overlap and readable fonts (`>= 10 px`).
* **Anti-Flicker & Anti-Z-Fighting:** Tightened projection clip planes via `rlSetClipPlanes(0.25, 320.0)` [1.2.1, 1.2.5] (`1280:1` ratio vs. Raylib's default `100,000:1`), enforced strict non-coplanar vertical offsets (`kFloorY = 0.000`, `kMarkingY = 0.014`, `kSkidY = 0.026`, `kStripeOutset = 0.016`), enabled `FLAG_MSAA_4X_HINT | FLAG_VSYNC_HINT`, clamped camera position inside garage walls/ceiling, and locked physics to a clamped `120 Hz` fixed timestep.
* **Procedural Audio & Mute:** Verified finite, non-clipping 44.1 kHz PCM synthesis for idle rotary lope, 7,900 RPM drift + tire screech + impact thud, and exact silence (`peak < 1e-5`) after toggling mute.

---

## Complete Source Files

### `CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.16)
project(TokyoRX7Drift LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

# Try system-installed raylib first; otherwise fetch Raylib 5.5 automatically.
find_package(raylib 5.0 QUIET)
if(NOT raylib_FOUND)
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(BUILD_GAMES OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        raylib
        GIT_REPOSITORY https://github.com/raysan5/raylib.git
        GIT_TAG 5.5
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(raylib)
endif()

# Core platform-independent simulation, audio DSP, garage geometry, and HUD layout
add_library(rx7_core STATIC
    src/garage.cpp
    src/car_physics.cpp
    src/audio_synth.cpp
    src/hud_layout.cpp
)
target_include_directories(rx7_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(MSVC)
    target_compile_options(rx7_core PRIVATE /W4)
else()
    target_compile_options(rx7_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Native playable game executable
add_executable(tokyo_rx7_drift
    src/renderer.cpp
    src/main.cpp
)
target_link_libraries(tokyo_rx7_drift PRIVATE rx7_core raylib)

if(APPLE)
    target_link_libraries(tokyo_rx7_drift PRIVATE
        "-framework IOKit"
        "-framework Cocoa"
        "-framework OpenGL"
    )
elseif(WIN32)
    target_link_libraries(tokyo_rx7_drift PRIVATE winmm)
endif()

# Automated headless test suite (physics, collisions, restart, HUD scaling, z-layers, audio)
enable_testing()
add_executable(rx7_drift_tests tests/test_suite.cpp)
target_link_libraries(rx7_drift_tests PRIVATE rx7_core)
add_test(NAME RX7DriftTests COMMAND rx7_drift_tests)

```

### `src/math_types.hpp`

```cpp
#pragma once

#include <algorithm>
#include <cmath>

namespace rx7 {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717959647692f;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kRadToDeg = 180.0f / kPi;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
    Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
    Vec2& operator-=(const Vec2& o) { x -= o.x; y -= o.y; return *this; }
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float Dot(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
inline float LengthSq(const Vec2& v) { return v.x * v.x + v.y * v.y; }
inline float Length(const Vec2& v) { return std::sqrt(LengthSq(v)); }

inline Vec2 Normalize(const Vec2& v) {
    float len = Length(v);
    if (len < 1e-6f) return {0.0f, 0.0f};
    return {v.x / len, v.y / len};
}

inline float Clamp(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline float Lerp(float a, float b, float t) {
    return a + (b - a) * t;
}

inline float MoveToward(float current, float target, float maxDelta) {
    if (std::fabs(target - current) <= maxDelta) return target;
    return current + (target > current ? maxDelta : -maxDelta);
}

inline float WrapAngle(float rad) {
    while (rad > kPi) rad -= kTwoPi;
    while (rad < -kPi) rad += kTwoPi;
    return rad;
}

} // namespace rx7

```

### `src/garage.hpp`

```cpp
#pragma once

#include "math_types.hpp"
#include <vector>

namespace rx7 {

// Explicit non-coplanar vertical layering constants to eliminate z-fighting.
namespace GarageLayers {
constexpr float kFloorY          = 0.000f;
constexpr float kMarkingY        = 0.014f; // Painted bay lines, arrows, zones
constexpr float kSkidY           = 0.026f; // Dynamic rubber skidmarks
constexpr float kCurbHeight      = 0.160f; // Raised concrete curb collars
constexpr float kCeilingY        = 4.700f; // Garage ceiling deck
constexpr float kWallHeight      = 1.350f; // Perimeter concrete parapet height
constexpr float kStripeOutset    = 0.016f; // Offset of hazard stripes from solid faces
constexpr float kClipNear        = 0.250f; // Tight depth buffer near plane
constexpr float kClipFar         = 320.0f; // Tight depth buffer far plane
} // namespace GarageLayers

struct BoxObstacle {
    Vec2 center;
    Vec2 halfSize;
    float height = 4.7f;
    bool isPillar = true; // Structural ceiling-to-floor column vs low curb island
};

struct CeilingLight {
    Vec2 pos;
    float length = 4.2f;
    bool warmTint = false;
};

struct ParkingMarking {
    Vec2 center;
    Vec2 size;
    float rotationDeg = 0.0f;
    bool isAccentYellow = false;
};

struct CollisionResult {
    bool hit = false;
    Vec2 correction{0.0f, 0.0f};
    Vec2 normal{0.0f, 0.0f};
    Vec2 contactPoint{0.0f, 0.0f};
    float penetration = 0.0f;
    bool hitPillar = false;
};

class TokyoGarage {
public:
    TokyoGarage();

    float HalfWidth() const { return halfWidth_; }
    float HalfLength() const { return halfLength_; }
    Vec2 SpawnPosition() const { return spawnPos_; }
    float SpawnYaw() const { return spawnYaw_; }

    const std::vector<BoxObstacle>& Obstacles() const { return obstacles_; }
    const std::vector<CeilingLight>& Lights() const { return lights_; }
    const std::vector<ParkingMarking>& Markings() const { return markings_; }

    CollisionResult ResolveCarFootprint(
        Vec2& pos,
        float yaw,
        float carHalfLength,
        float carHalfWidth) const;

    float NearestPillarClearance(const Vec2& pos, float carRadius) const;

private:
    float halfWidth_ = 46.0f;  // 92m total X span
    float halfLength_ = 32.0f; // 64m total Z span
    Vec2 spawnPos_{-31.0f, 18.0f};
    float spawnYaw_ = 0.0f;    // Facing +X down the main straightaway

    std::vector<BoxObstacle> obstacles_;
    std::vector<CeilingLight> lights_;
    std::vector<ParkingMarking> markings_;
};

} // namespace rx7

```

### `src/garage.cpp`

```cpp
#include "garage.hpp"

#include <array>
#include <cmath>
#include <limits>

namespace rx7 {

TokyoGarage::TokyoGarage() {
    // Structural pillars arranged in a spacious 4x2 grid for sweeping drifts,
    // figure-eights, and tight pillar-clip transitions.
    const float pillarXs[4] = {-24.0f, -8.0f, 8.0f, 24.0f};
    const float pillarZs[2] = {-10.0f, 10.0f};

    for (float px : pillarXs) {
        for (float pz : pillarZs) {
            obstacles_.push_back({{px, pz}, {0.85f, 0.85f}, GarageLayers::kCeilingY, true});
        }
    }

    // Two central low concrete median islands to define hairpins and chicanes
    obstacles_.push_back({{-16.0f, 0.0f}, {3.2f, 0.85f}, 0.55f, false});
    obstacles_.push_back({{16.0f, 0.0f}, {3.2f, 0.85f}, 0.55f, false});

    // Overhead fluorescent ceiling strip lights across the deck
    const float lightXs[6] = {-36.0f, -22.0f, -8.0f, 8.0f, 22.0f, 36.0f};
    const float lightZs[3] = {-20.0f, 0.0f, 20.0f};
    for (int ix = 0; ix < 6; ++ix) {
        for (int iz = 0; iz < 3; ++iz) {
            lights_.push_back({{lightXs[ix], lightZs[iz]}, 5.2f, ((ix + iz) % 2 == 0)});
        }
    }

    // Outer perimeter lane guide lines (yellow Japanese drift-deck edge stripes)
    markings_.push_back({{0.0f, -29.8f}, {87.0f, 0.22f}, 0.0f, true});
    markings_.push_back({{0.0f, 29.8f}, {87.0f, 0.22f}, 0.0f, true});
    markings_.push_back({{-43.8f, 0.0f}, {0.22f, 59.8f}, 0.0f, true});
    markings_.push_back({{43.8f, 0.0f}, {0.22f, 59.8f}, 0.0f, true});

    // Inner lane center dashed lines along north & south sweepers
    for (float x = -34.0f; x <= 34.0f; x += 6.5f) {
        markings_.push_back({{x, 20.0f}, {3.0f, 0.16f}, 0.0f, false});
        markings_.push_back({{x, -20.0f}, {3.0f, 0.16f}, 0.0f, false});
    }

    // Parking bay dividers along top and bottom concrete margins
    for (float x = -38.0f; x <= 38.0f; x += 4.0f) {
        markings_.push_back({{x, -27.2f}, {0.14f, 4.8f}, 0.0f, false});
        markings_.push_back({{x, 27.2f}, {0.14f, 4.8f}, 0.0f, false});
    }

    // Central drift arena box outline between pillars
    markings_.push_back({{0.0f, 6.2f}, {12.0f, 0.18f}, 0.0f, true});
    markings_.push_back({{0.0f, -6.2f}, {12.0f, 0.18f}, 0.0f, true});
}

CollisionResult TokyoGarage::ResolveCarFootprint(
    Vec2& pos,
    float yaw,
    float carHalfLength,
    float carHalfWidth) const {
    CollisionResult result;
    const float c = std::cos(yaw);
    const float s = std::sin(yaw);
    const Vec2 fwd{c, s};
    const Vec2 right{-s, c};

    // 8-point perimeter sample (4 corners + 4 mid-edges) for accurate OBB vs AABB contact
    const std::array<Vec2, 8> localPts = {{
        { carHalfLength,  carHalfWidth},
        { carHalfLength, -carHalfWidth},
        {-carHalfLength,  carHalfWidth},
        {-carHalfLength, -carHalfWidth},
        { carHalfLength,  0.0f},
        {-carHalfLength,  0.0f},
        { 0.0f,           carHalfWidth},
        { 0.0f,          -carHalfWidth},
    }};

    const float wallMargin = 0.05f;
    const float maxWallX = halfWidth_ - wallMargin;
    const float maxWallZ = halfLength_ - wallMargin;

    for (int iter = 0; iter < 4; ++iter) {
        bool anyPenetration = false;

        // 1. Check outer garage perimeter walls
        for (const Vec2& lp : localPts) {
            Vec2 wp = pos + fwd * lp.x + right * lp.y;

            auto applyWallPush = [&](float pen, const Vec2& n) {
                if (pen > 0.0f) {
                    pos += n * pen;
                    result.correction += n * pen;
                    if (!result.hit || pen > result.penetration) {
                        result.hit = true;
                        result.normal = n;
                        result.contactPoint = wp;
                        result.penetration = pen;
                        result.hitPillar = false;
                    }
                    anyPenetration = true;
                }
            };

            if (wp.x > maxWallX)  applyWallPush(wp.x - maxWallX,  {-1.0f,  0.0f});
            if (wp.x < -maxWallX) applyWallPush(-maxWallX - wp.x, { 1.0f,  0.0f});
            if (wp.y > maxWallZ)  applyWallPush(wp.y - maxWallZ,  { 0.0f, -1.0f});
            if (wp.y < -maxWallZ) applyWallPush(-maxWallZ - wp.y, { 0.0f,  1.0f});
        }

        // 2. Check concrete pillars and islands (including curb collar radius)
        for (const BoxObstacle& obs : obstacles_) {
            const float pad = obs.isPillar ? 0.16f : 0.06f;
            const float hx = obs.halfSize.x + pad;
            const float hz = obs.halfSize.y + pad;

            const float maxCarR = std::sqrt(carHalfLength * carHalfLength + carHalfWidth * carHalfWidth);
            const float maxObsR = std::sqrt(hx * hx + hz * hz);
            const Vec2 diff = pos - obs.center;
            if (LengthSq(diff) > (maxCarR + maxObsR + 0.5f) * (maxCarR + maxObsR + 0.5f)) {
                continue;
            }

            for (const Vec2& lp : localPts) {
                Vec2 wp = pos + fwd * lp.x + right * lp.y;
                float dx = wp.x - obs.center.x;
                float dz = wp.y - obs.center.y;

                if (std::fabs(dx) < hx && std::fabs(dz) < hz) {
                    float penX = hx - std::fabs(dx);
                    float penZ = hz - std::fabs(dz);
                    Vec2 n{0.0f, 0.0f};
                    float pen = 0.0f;
                    if (penX < penZ) {
                        n = {(dx >= 0.0f) ? 1.0f : -1.0f, 0.0f};
                        pen = penX;
                    } else {
                        n = {0.0f, (dz >= 0.0f) ? 1.0f : -1.0f};
                        pen = penZ;
                    }
                    pos += n * pen;
                    result.correction += n * pen;
                    if (!result.hit || pen > result.penetration) {
                        result.hit = true;
                        result.normal = n;
                        result.contactPoint = wp;
                        result.penetration = pen;
                        result.hitPillar = obs.isPillar;
                    }
                    anyPenetration = true;
                }
            }

            const std::array<Vec2, 4> obsCorners = {{
                {obs.center.x + hx, obs.center.y + hz},
                {obs.center.x + hx, obs.center.y - hz},
                {obs.center.x - hx, obs.center.y + hz},
                {obs.center.x - hx, obs.center.y - hz},
            }};
            for (const Vec2& oc : obsCorners) {
                Vec2 rel = oc - pos;
                float localX = Dot(rel, fwd);
                float localY = Dot(rel, right);
                if (std::fabs(localX) < carHalfLength && std::fabs(localY) < carHalfWidth) {
                    float penX = carHalfLength - std::fabs(localX);
                    float penY = carHalfWidth - std::fabs(localY);
                    Vec2 n{0.0f, 0.0f};
                    float pen = 0.0f;
                    if (penX < penY) {
                        n = fwd * ((localX >= 0.0f) ? -1.0f : 1.0f);
                        pen = penX;
                    } else {
                        n = right * ((localY >= 0.0f) ? -1.0f : 1.0f);
                        pen = penY;
                    }
                    pos += n * pen;
                    result.correction += n * pen;
                    if (!result.hit || pen > result.penetration) {
                        result.hit = true;
                        result.normal = n;
                        result.contactPoint = oc;
                        result.penetration = pen;
                        result.hitPillar = obs.isPillar;
                    }
                    anyPenetration = true;
                }
            }
        }

        if (!anyPenetration) break;
    }

    return result;
}

float TokyoGarage::NearestPillarClearance(const Vec2& pos, float carRadius) const {
    float best = std::numeric_limits<float>::max();
    for (const BoxObstacle& obs : obstacles_) {
        if (!obs.isPillar) continue;
        float dx = std::max(0.0f, std::fabs(pos.x - obs.center.x) - (obs.halfSize.x + 0.16f));
        float dz = std::max(0.0f, std::fabs(pos.y - obs.center.y) - (obs.halfSize.y + 0.16f));
        float dist = std::sqrt(dx * dx + dz * dz) - carRadius;
        if (dist < best) best = dist;
    }
    return best;
}

} // namespace rx7

```

### `src/car_physics.hpp`

```cpp
#pragma once

#include "garage.hpp"
#include "math_types.hpp"
#include <deque>
#include <vector>

namespace rx7 {

struct ControlInput {
    float throttle = 0.0f;   // 0..1
    float brake = 0.0f;      // 0..1 (also acts as reverse when nearly stopped)
    float steer = 0.0f;      // -1 (left) .. +1 (right)
    bool handbrake = false;
};

struct SkidSegment {
    Vec2 start;
    Vec2 end;
    float alpha = 0.0f; // 0..1 intensity
};

struct SmokePuff {
    Vec3 pos;
    Vec3 vel;
    float radius = 0.25f;
    float life = 0.0f;
    float maxLife = 1.0f;
};

struct CarState {
    // Kinematics (world XZ plane; +X is yaw=0, +Z is right at yaw=0)
    Vec2 pos{0.0f, 0.0f};
    Vec2 vel{0.0f, 0.0f};
    float yaw = 0.0f;
    float yawRate = 0.0f;
    float steerAngle = 0.0f; // Front wheel steering angle (radians)
    float wheelSpin = 0.0f;  // Cumulative visual wheel rotation (radians)

    // Weight transfer & suspension attitude
    float longAccel = 0.0f;      // Local forward acceleration (m/s^2)
    float latAccel = 0.0f;       // Local lateral acceleration (m/s^2)
    float frontLoadFrac = 0.50f; // 0.26..0.74 (0.50 = 50:50 static RX-7 balance)
    float rightLoadFrac = 0.50f; // 0.22..0.78 (lateral load transfer)
    float pitchRad = 0.0f;       // Positive = nose up (squat), negative = nose dive
    float pitchVel = 0.0f;
    float rollRad = 0.0f;        // Body roll angle
    float rollVel = 0.0f;

    // Drivetrain (13B-REW Sequential Twin-Turbo Rotary)
    float rpm = 1050.0f;
    int gear = 1;                // -1 = R, 1..5 = forward gears
    float boost = 0.0f;          // 0..1 turbo boost pressure
    float bovTimer = 0.0f;       // Blow-off valve flutter trigger timer
    float backfireTimer = 0.0f;  // Exhaust flash on lift-off
    float prevThrottle = 0.0f;

    // Telemetry & drift scoring
    float speedMs = 0.0f;
    float speedKmh = 0.0f;
    float slipAngleDeg = 0.0f;   // Chassis drift angle in degrees
    float rearTireSlip = 0.0f;   // 0..1 normalized tire screech/smoke intensity
    bool isDrifting = false;
    bool brakeLightsOn = false;
    bool reversing = false;

    float currentDriftScore = 0.0f;
    float totalScore = 0.0f;
    float bestDriftScore = 0.0f;
    float comboMultiplier = 1.0f;
    float driftGraceTimer = 0.0f;
    bool pillarProximityActive = false;

    // Collision feedback
    float lastImpactSpeed = 0.0f;
    float impactFlashTimer = 0.0f;
    float cameraShake = 0.0f;
};

class Rx7Simulation {
public:
    static constexpr float kHalfLength = 2.14f; // RX-7 FD3S ~4.28m long
    static constexpr float kHalfWidth  = 0.88f; // RX-7 FD3S ~1.76m wide
    static constexpr float kWheelbase  = 2.426f;
    static constexpr float kTrackWidth = 1.46f;
    static constexpr float kCgHeight   = 0.46f;
    static constexpr float kMassKg     = 1280.0f;
    static constexpr float kGravity    = 9.81f;

    Rx7Simulation();

    void Reset(const TokyoGarage& garage);
    void Step(float dt, const ControlInput& input, const TokyoGarage& garage);

    const CarState& State() const { return state_; }
    const std::deque<SkidSegment>& Skids() const { return skids_; }
    const std::vector<SmokePuff>& Smoke() const { return smoke_; }

    CarState& MutableStateForTests() { return state_; }

private:
    void UpdateWeightTransfer(float dt);
    void UpdateDrivetrain(float dt, float localVx, const ControlInput& input);
    void UpdateDriftScoring(float dt, const TokyoGarage& garage);
    void UpdateEffects(float dt, float localVx);

    CarState state_;
    std::deque<SkidSegment> skids_;
    std::vector<SmokePuff> smoke_;

    Vec2 prevRearLeft_{0.0f, 0.0f};
    Vec2 prevRearRight_{0.0f, 0.0f};
    bool hasPrevSkidPos_ = false;
    float smokeAccum_ = 0.0f;
    unsigned int rngState_ = 0x9E3779B9u;

    float NextRand01();
};

} // namespace rx7

```

### `src/car_physics.cpp`

```cpp
#include "car_physics.hpp"

#include <algorithm>
#include <cmath>

namespace rx7 {

namespace {

// Smooth Pacejka-inspired lateral friction curve:
// Peaks around 11-14 deg slip and drops gradually so drifts remain wide and controllable.
float TireLateralForce(float slipAngleRad, float normalLoadN, float peakMu, float slideMu) {
    const float absSlip = std::fabs(slipAngleRad);
    const float stiffness = 7.4f;
    const float shape = 1.42f;
    const float raw = std::sin(shape * std::atan(stiffness * absSlip));
    const float slideBlend = Clamp((absSlip - 0.24f) / 0.55f, 0.0f, 1.0f);
    const float effectiveMu = Lerp(peakMu, slideMu, slideBlend);
    const float sign = (slipAngleRad >= 0.0f) ? 1.0f : -1.0f;
    return -sign * effectiveMu * normalLoadN * raw;
}

} // namespace

Rx7Simulation::Rx7Simulation() {
    smoke_.reserve(200);
}

float Rx7Simulation::NextRand01() {
    rngState_ ^= rngState_ << 13;
    rngState_ ^= rngState_ >> 17;
    rngState_ ^= rngState_ << 5;
    return static_cast<float>(rngState_ & 0xFFFFu) / 65535.0f;
}

void Rx7Simulation::Reset(const TokyoGarage& garage) {
    state_ = CarState{};
    state_.pos = garage.SpawnPosition();
    state_.yaw = garage.SpawnYaw();
    state_.frontLoadFrac = 0.50f;
    state_.rightLoadFrac = 0.50f;
    state_.rpm = 1050.0f;
    state_.gear = 1;

    skids_.clear();
    smoke_.clear();
    hasPrevSkidPos_ = false;
    smokeAccum_ = 0.0f;
}

void Rx7Simulation::Step(float dt, const ControlInput& input, const TokyoGarage& garage) {
    dt = Clamp(dt, 0.0005f, 0.05f);
    state_.lastImpactSpeed = 0.0f;

    const float c = std::cos(state_.yaw);
    const float s = std::sin(state_.yaw);
    const Vec2 fwd{c, s};
    const Vec2 right{-s, c};

    const float localVx = Dot(state_.vel, fwd);
    const float localVy = Dot(state_.vel, right);
    const float speed = Length(state_.vel);
    const float prevLocalVx = localVx;
    const float prevLocalVy = localVy;

    // 1. Speed-sensitive steering + subtle pneumatic-trail self-aligning caster when drifting
    const float maxSteer = 0.84f; // ~48 deg drift-spec FD knuckle lock for crisp countersteer
    const float speedFactor = 1.0f / (1.0f + speed * 0.020f);
    float desiredSteer = Clamp(input.steer, -1.0f, 1.0f) * maxSteer * Lerp(0.68f, 1.0f, speedFactor);

    if (speed > 4.0f && std::fabs(localVy) > 1.0f && std::fabs(input.steer) < 0.05f) {
        const float velSlip = std::atan2(localVy, std::max(std::fabs(localVx), 2.0f));
        desiredSteer = Clamp(velSlip * 0.55f, -0.48f, 0.48f);
    }

    const float steerRate = (std::fabs(desiredSteer) > std::fabs(state_.steerAngle)) ? 5.8f : 7.6f;
    state_.steerAngle = MoveToward(state_.steerAngle, desiredSteer, steerRate * dt);

    // 2. Normal loads from dynamic weight transfer (50:50 static RX-7 distribution)
    const float totalWeightN = kMassKg * kGravity;
    const float frontLoadN = totalWeightN * state_.frontLoadFrac;
    const float rearLoadN  = totalWeightN * (1.0f - state_.frontLoadFrac);

    // 3. Longitudinal propulsion / braking / reverse
    const float aDist = kWheelbase * 0.50f;
    const float bDist = kWheelbase * 0.50f;

    float driveForce = 0.0f;
    state_.brakeLightsOn = (input.brake > 0.08f) || input.handbrake;
    state_.reversing = false;

    if (input.throttle > 0.02f) {
        const float powerCurve = Lerp(1.10f, 0.72f, Clamp(speed / 44.0f, 0.0f, 1.0f));
        driveForce += input.throttle * 9400.0f * powerCurve;
    }

    if (input.brake > 0.02f) {
        if (localVx > 0.9f) {
            driveForce -= input.brake * 13800.0f;
        } else {
            state_.reversing = true;
            driveForce -= input.brake * 4400.0f;
        }
    }

    if (input.handbrake) {
        const float hbSign = (localVx >= 0.0f) ? 1.0f : -1.0f;
        if (std::fabs(localVx) > 0.25f) {
            driveForce -= hbSign * 3800.0f;
        }
    }

    const float aeroDrag = -0.38f * localVx * std::fabs(localVx);
    const float rollingDrag = -165.0f * (std::fabs(localVx) > 0.05f ? (localVx > 0.0f ? 1.0f : -1.0f) : localVx * 20.0f);
    float totalLongForce = driveForce + aeroDrag + rollingDrag;

    // 4. Axle slip angles & Pacejka lateral tire forces
    if (speed > 0.35f || std::fabs(state_.yawRate) > 0.05f) {
        const float vxSafe = std::max(std::fabs(localVx), 1.4f);
        const float dirSign = (localVx >= -0.1f) ? 1.0f : -1.0f;

        const float alphaFront = std::atan2(localVy + state_.yawRate * aDist, vxSafe) - state_.steerAngle * dirSign;
        const float alphaRear  = std::atan2(localVy - state_.yawRate * bDist, vxSafe);

        // Front bites eagerly under trail-braking weight transfer;
        // Rear loses lateral capacity via traction-circle wheelspin under throttle or handbrake.
        const float frontPeakMu  = 1.32f;
        const float frontSlideMu = 1.12f;

        const float slipSoFar = std::fabs(std::atan2(localVy, vxSafe));
        const float wheelspinFactor = input.throttle * Clamp(speed / 6.5f, 0.0f, 1.0f);
        const float powerSlideLoss = wheelspinFactor * (0.36f + 0.24f * Clamp(slipSoFar / 0.35f, 0.0f, 1.0f));
        float rearPeakMu  = Clamp(1.06f - powerSlideLoss, 0.38f, 1.06f);
        float rearSlideMu = Clamp(0.76f - powerSlideLoss * 0.65f, 0.30f, 0.76f);

        if (input.handbrake) {
            rearPeakMu  = 0.16f;
            rearSlideMu = 0.14f;
        }

        const float frontLatForce = TireLateralForce(alphaFront, frontLoadN, frontPeakMu, frontSlideMu);
        const float rearLatForce  = TireLateralForce(alphaRear,  rearLoadN,  rearPeakMu,  rearSlideMu);

        const float frontLatX = -frontLatForce * std::sin(state_.steerAngle);
        const float frontLatY =  frontLatForce * std::cos(state_.steerAngle);
        totalLongForce += frontLatX;

        const float lateralTotal = frontLatY + rearLatForce;

        const float bodySlip = std::atan2(localVy, vxSafe);
        const float excessSlip = std::max(0.0f, std::fabs(bodySlip) - 0.62f); // > ~35.5 deg
        const float antiSpinTorque = (bodySlip >= 0.0f ? 1.0f : -1.0f) * excessSlip * 10500.0f;
        const float driftDamping = -480.0f * state_.yawRate * (1.0f + 0.85f * std::fabs(bodySlip));
        const float yawTorque = aDist * frontLatY - bDist * rearLatForce + driftDamping + antiSpinTorque;

        // Integrate world velocity directly in inertial frame
        const float axLocal = totalLongForce / kMassKg;
        const float ayLocal = lateralTotal / kMassKg;
        const Vec2 worldAccel = fwd * axLocal + right * ayLocal;
        state_.vel += worldAccel * dt;

        const float inertiaZ = 1520.0f; // kg*m^2 (compact mid-front rotary mass centralization)
        state_.yawRate += (yawTorque / inertiaZ) * dt;
        state_.yawRate = Clamp(state_.yawRate, -2.6f, 2.6f);

        const float slipMag = std::fabs(alphaRear) * Clamp(speed / 5.0f, 0.0f, 1.2f);
        const float hbSlip = input.handbrake && speed > 2.0f ? 0.85f : 0.0f;
        const float wheelSpinSlip = (input.throttle > 0.7f && std::fabs(alphaRear) > 0.16f) ? 0.35f : 0.0f;
        state_.rearTireSlip = Clamp((slipMag - 0.12f) * 1.45f + hbSlip + wheelSpinSlip, 0.0f, 1.0f);
    } else {
        const float newLocalVx = localVx + (totalLongForce / kMassKg) * dt;
        const float dampedVx = (std::fabs(input.throttle) < 0.02f && std::fabs(input.brake) < 0.02f && std::fabs(newLocalVx) < 0.25f)
            ? 0.0f : newLocalVx;
        state_.vel = fwd * dampedVx + right * (localVy * std::exp(-12.0f * dt));
        state_.yawRate *= std::exp(-14.0f * dt);
        state_.rearTireSlip = 0.0f;
    }

    // 5. Integrate pose
    state_.yaw = WrapAngle(state_.yaw + state_.yawRate * dt);
    state_.pos += state_.vel * dt;

    // 6. Measure local accelerations for weight transfer before collision impulses
    const float nc = std::cos(state_.yaw);
    const float ns = std::sin(state_.yaw);
    const Vec2 newFwd{nc, ns};
    const Vec2 newRight{-ns, nc};
    const float postVx = Dot(state_.vel, newFwd);
    const float postVy = Dot(state_.vel, newRight);

    const float rawAx = Clamp((postVx - prevLocalVx) / dt - state_.yawRate * postVy, -18.0f, 18.0f);
    const float rawAy = Clamp((postVy - prevLocalVy) / dt + state_.yawRate * postVx, -18.0f, 18.0f);
    state_.longAccel = Lerp(state_.longAccel, rawAx, Clamp(dt * 12.0f, 0.0f, 1.0f));
    state_.latAccel  = Lerp(state_.latAccel,  rawAy, Clamp(dt * 12.0f, 0.0f, 1.0f));

    // 7. Garage pillar & perimeter wall collisions
    CollisionResult col = garage.ResolveCarFootprint(state_.pos, state_.yaw, kHalfLength, kHalfWidth);
    if (col.hit) {
        const float vn = Dot(state_.vel, col.normal);
        if (vn < 0.0f) {
            const float impactSpeed = -vn;
            state_.lastImpactSpeed = impactSpeed;

            const float restitution = 0.22f;
            const Vec2 normalVel = col.normal * vn;
            const Vec2 tangentVel = state_.vel - normalVel;
            state_.vel = tangentVel * 0.86f - normalVel * restitution;

            const Vec2 arm = col.contactPoint - state_.pos;
            const float cross = arm.x * col.normal.y - arm.y * col.normal.x;
            state_.yawRate += Clamp(cross * impactSpeed * 0.14f, -1.6f, 1.6f);

            if (impactSpeed > 1.8f) {
                state_.cameraShake = Clamp(state_.cameraShake + impactSpeed * 0.035f, 0.0f, 0.45f);
            }
            if (impactSpeed > 4.2f) {
                state_.currentDriftScore = 0.0f;
                state_.comboMultiplier = 1.0f;
                state_.isDrifting = false;
                state_.impactFlashTimer = 0.45f;
            }
        }
    }

    // 8. Derived speed, slip angle, weight transfer springs, rotary RPM, drift score, FX
    state_.speedMs = Length(state_.vel);
    state_.speedKmh = state_.speedMs * 3.6f;

    const float finalVx = Dot(state_.vel, newFwd);
    const float finalVy = Dot(state_.vel, newRight);
    state_.wheelSpin += (finalVx / 0.315f) * dt;

    if (state_.speedMs > 1.5f) {
        state_.slipAngleDeg = std::atan2(finalVy, std::max(std::fabs(finalVx), 0.5f)) * kRadToDeg;
    } else {
        state_.slipAngleDeg = 0.0f;
    }

    UpdateWeightTransfer(dt);
    UpdateDrivetrain(dt, finalVx, input);
    UpdateDriftScoring(dt, garage);
    UpdateEffects(dt, finalVx);

    state_.impactFlashTimer = std::max(0.0f, state_.impactFlashTimer - dt);
    state_.cameraShake = std::max(0.0f, state_.cameraShake - dt * 1.4f);
}

void Rx7Simulation::UpdateWeightTransfer(float dt) {
    const float dFront = Clamp(-(state_.longAccel * kCgHeight) / (kGravity * kWheelbase), -0.24f, 0.24f);
    const float dRight = Clamp((state_.latAccel * kCgHeight) / (kGravity * kTrackWidth), -0.28f, 0.28f);

    state_.frontLoadFrac = Clamp(0.50f + dFront, 0.26f, 0.74f);
    state_.rightLoadFrac = Clamp(0.50f + dRight, 0.22f, 0.78f);

    const float targetPitch = Clamp(state_.longAccel * 0.0052f, -0.065f, 0.055f);
    const float targetRoll  = Clamp(-state_.latAccel * 0.0085f, -0.105f, 0.105f);

    const float omega = 11.5f;
    const float zeta  = 0.72f;

    const float pitchAccel = omega * omega * (targetPitch - state_.pitchRad) - 2.0f * zeta * omega * state_.pitchVel;
    state_.pitchVel += pitchAccel * dt;
    state_.pitchRad += state_.pitchVel * dt;

    const float rollAccel = omega * omega * (targetRoll - state_.rollRad) - 2.0f * zeta * omega * state_.rollVel;
    state_.rollVel += rollAccel * dt;
    state_.rollRad += state_.rollVel * dt;
}

void Rx7Simulation::UpdateDrivetrain(float dt, float localVx, const ControlInput& input) {
    static constexpr float kGearSpeeds[6] = {0.0f, 15.0f, 25.0f, 36.0f, 48.0f, 64.0f};
    const float absVx = std::fabs(localVx);

    if (state_.reversing) {
        state_.gear = -1;
    } else {
        if (state_.gear < 1) state_.gear = 1;
        while (state_.gear < 5 && absVx > kGearSpeeds[state_.gear] * 0.92f) {
            ++state_.gear;
        }
        while (state_.gear > 1 && absVx < kGearSpeeds[state_.gear - 1] * 0.72f) {
            --state_.gear;
        }
    }

    const float gearTop = (state_.gear < 1) ? 14.0f : kGearSpeeds[state_.gear];
    const float gearBase = (state_.gear <= 1) ? 0.0f : kGearSpeeds[state_.gear - 1] * 0.55f;
    const float wheelRatio = Clamp((absVx - gearBase) / std::max(gearTop - gearBase, 4.0f), 0.0f, 1.05f);

    const float slipRevBoost = state_.rearTireSlip * input.throttle * 1450.0f;
    const float freeRev = (absVx < 1.2f) ? input.throttle * 4800.0f : 0.0f;
    const float targetRpm = Clamp(1050.0f + wheelRatio * 7250.0f + slipRevBoost + freeRev, 1000.0f, 8650.0f);

    const float rpmRate = (targetRpm > state_.rpm) ? 10.0f : 6.5f;
    state_.rpm = Lerp(state_.rpm, targetRpm, Clamp(dt * rpmRate, 0.0f, 1.0f));

    const float targetBoost = (input.throttle > 0.25f && state_.rpm > 2800.0f)
        ? Clamp((state_.rpm - 2400.0f) / 4800.0f * input.throttle, 0.0f, 1.0f)
        : 0.0f;

    if (state_.prevThrottle > 0.55f && input.throttle < 0.15f && state_.boost > 0.45f) {
        state_.bovTimer = 0.42f;
        state_.backfireTimer = 0.18f;
    }

    state_.boost = Lerp(state_.boost, targetBoost, Clamp(dt * (targetBoost > state_.boost ? 4.2f : 9.0f), 0.0f, 1.0f));
    state_.bovTimer = std::max(0.0f, state_.bovTimer - dt);
    state_.backfireTimer = std::max(0.0f, state_.backfireTimer - dt);
    state_.prevThrottle = input.throttle;
}

void Rx7Simulation::UpdateDriftScoring(float dt, const TokyoGarage& garage) {
    const float absSlip = std::fabs(state_.slipAngleDeg);
    const bool validDrift = (state_.speedMs > 5.0f && absSlip >= 11.0f && absSlip <= 78.0f && !state_.reversing);

    const float pillarDist = garage.NearestPillarClearance(state_.pos, 1.15f);
    state_.pillarProximityActive = validDrift && (pillarDist < 2.6f);

    if (validDrift) {
        state_.isDrifting = true;
        state_.driftGraceTimer = 0.75f;
        const float angleFactor = Clamp((absSlip - 8.0f) / 38.0f, 0.2f, 1.8f);
        const float speedFactor = Clamp(state_.speedKmh / 48.0f, 0.4f, 2.2f);
        const float proximityBonus = state_.pillarProximityActive ? 1.65f : 1.0f;

        state_.comboMultiplier = Clamp(state_.comboMultiplier + dt * 0.28f * proximityBonus, 1.0f, 5.0f);
        state_.currentDriftScore += dt * 160.0f * angleFactor * speedFactor * state_.comboMultiplier * proximityBonus;
    } else if (state_.isDrifting) {
        state_.driftGraceTimer -= dt;
        if (state_.driftGraceTimer <= 0.0f) {
            state_.totalScore += state_.currentDriftScore;
            if (state_.currentDriftScore > state_.bestDriftScore) {
                state_.bestDriftScore = state_.currentDriftScore;
            }
            state_.currentDriftScore = 0.0f;
            state_.comboMultiplier = 1.0f;
            state_.isDrifting = false;
        }
    }
}

void Rx7Simulation::UpdateEffects(float dt, float /*localVx*/) {
    const float c = std::cos(state_.yaw);
    const float s = std::sin(state_.yaw);
    const Vec2 fwd{c, s};
    const Vec2 right{-s, c};

    const Vec2 rearCenter = state_.pos - fwd * (kWheelbase * 0.50f);
    const Vec2 rearLeft  = rearCenter - right * (kTrackWidth * 0.50f);
    const Vec2 rearRight = rearCenter + right * (kTrackWidth * 0.50f);

    if (state_.rearTireSlip > 0.16f && state_.speedMs > 2.2f) {
        if (hasPrevSkidPos_) {
            const float distSq = LengthSq(rearLeft - prevRearLeft_);
            if (distSq > 0.06f && distSq < 6.0f) {
                const float alpha = Clamp(state_.rearTireSlip * 0.85f, 0.15f, 0.85f);
                skids_.push_back({prevRearLeft_, rearLeft, alpha});
                skids_.push_back({prevRearRight_, rearRight, alpha});
                while (skids_.size() > 640) {
                    skids_.pop_front();
                }
                prevRearLeft_ = rearLeft;
                prevRearRight_ = rearRight;
            }
        } else {
            prevRearLeft_ = rearLeft;
            prevRearRight_ = rearRight;
            hasPrevSkidPos_ = true;
        }

        smokeAccum_ += dt * (18.0f + 34.0f * state_.rearTireSlip);
        while (smokeAccum_ >= 1.0f) {
            smokeAccum_ -= 1.0f;
            const Vec2& wheelPos = (NextRand01() > 0.5f) ? rearLeft : rearRight;
            SmokePuff p;
            p.pos = {wheelPos.x, 0.18f, wheelPos.y};
            p.vel = {
                state_.vel.x * 0.18f + (NextRand01() - 0.5f) * 1.1f,
                0.75f + NextRand01() * 0.85f,
                state_.vel.y * 0.18f + (NextRand01() - 0.5f) * 1.1f
            };
            p.radius = 0.24f + NextRand01() * 0.14f;
            p.maxLife = 0.75f + NextRand01() * 0.45f;
            p.life = p.maxLife;
            if (smoke_.size() < 180) {
                smoke_.push_back(p);
            }
        }
    } else {
        hasPrevSkidPos_ = false;
    }

    for (std::size_t i = 0; i < smoke_.size(); ) {
        SmokePuff& p = smoke_[i];
        p.life -= dt;
        if (p.life <= 0.0f) {
            smoke_[i] = smoke_.back();
            smoke_.pop_back();
        } else {
            p.pos = p.pos + p.vel * dt;
            p.vel = p.vel * std::exp(-2.2f * dt);
            p.radius += dt * 0.65f;
            ++i;
        }
    }
}

} // namespace rx7

```

### `src/audio_synth.hpp`

```cpp
#pragma once

#include <atomic>
#include <cstdint>

namespace rx7 {

struct AudioTelemetry {
    float rpm = 1050.0f;
    float throttle = 0.0f;
    float boost = 0.0f;
    float bovTimer = 0.0f;
    float tireSlip = 0.0f;
    float speedKmh = 0.0f;
    float impactSpeed = 0.0f;
};

// Lock-free procedural audio engine for 13B-REW rotary engine, turbo spool/BOV,
// filtered tire screech, collision thud, and click-free mute ramping.
class AudioSynth {
public:
    explicit AudioSynth(float sampleRate = 44100.0f);

    void PushTelemetry(const AudioTelemetry& t);
    void SetMuted(bool muted);
    bool IsMuted() const { return muted_.load(std::memory_order_relaxed); }
    void ToggleMute();

    void RenderMonoFloat(float* outBuffer, unsigned int frames);

private:
    float sampleRate_ = 44100.0f;

    std::atomic<float> rpm_{1050.0f};
    std::atomic<float> throttle_{0.0f};
    std::atomic<float> boost_{0.0f};
    std::atomic<float> bovTimer_{0.0f};
    std::atomic<float> tireSlip_{0.0f};
    std::atomic<float> speedKmh_{0.0f};
    std::atomic<float> pendingImpact_{0.0f};
    std::atomic<bool>  muted_{false};

    float masterGain_ = 1.0f;
    float smoothRpm_ = 1050.0f;
    float smoothThrottle_ = 0.0f;
    float smoothSlip_ = 0.0f;

    float rotaryPhase_ = 0.0f;
    float brapPhase_ = 0.0f;
    float turboPhase_ = 0.0f;
    float bovPhase_ = 0.0f;

    float thudEnv_ = 0.0f;
    float thudPhase_ = 0.0f;

    float bp1Low_ = 0.0f, bp1Band_ = 0.0f;
    float bp2Low_ = 0.0f, bp2Band_ = 0.0f;
    float engLp_ = 0.0f;

    uint32_t noiseState_ = 0x12345678u;
    float NextNoise();
};

} // namespace rx7

```

### `src/audio_synth.cpp`

```cpp
#include "audio_synth.hpp"
#include "math_types.hpp"

#include <cmath>

namespace rx7 {

AudioSynth::AudioSynth(float sampleRate)
    : sampleRate_(sampleRate > 8000.0f ? sampleRate : 44100.0f) {}

void AudioSynth::PushTelemetry(const AudioTelemetry& t) {
    rpm_.store(Clamp(t.rpm, 800.0f, 9200.0f), std::memory_order_relaxed);
    throttle_.store(Clamp(t.throttle, 0.0f, 1.0f), std::memory_order_relaxed);
    boost_.store(Clamp(t.boost, 0.0f, 1.0f), std::memory_order_relaxed);
    bovTimer_.store(Clamp(t.bovTimer, 0.0f, 1.0f), std::memory_order_relaxed);
    tireSlip_.store(Clamp(t.tireSlip, 0.0f, 1.0f), std::memory_order_relaxed);
    speedKmh_.store(Clamp(t.speedKmh, 0.0f, 220.0f), std::memory_order_relaxed);

    if (t.impactSpeed > 1.2f) {
        float prev = pendingImpact_.load(std::memory_order_relaxed);
        if (t.impactSpeed > prev) {
            pendingImpact_.store(t.impactSpeed, std::memory_order_relaxed);
        }
    }
}

void AudioSynth::SetMuted(bool muted) {
    muted_.store(muted, std::memory_order_relaxed);
}

void AudioSynth::ToggleMute() {
    bool cur = muted_.load(std::memory_order_relaxed);
    muted_.store(!cur, std::memory_order_relaxed);
}

float AudioSynth::NextNoise() {
    noiseState_ ^= noiseState_ << 13;
    noiseState_ ^= noiseState_ >> 17;
    noiseState_ ^= noiseState_ << 5;
    return (static_cast<float>(noiseState_ & 0xFFFFu) / 32767.5f) - 1.0f;
}

void AudioSynth::RenderMonoFloat(float* outBuffer, unsigned int frames) {
    if (!outBuffer || frames == 0) return;

    const float targetRpm      = rpm_.load(std::memory_order_relaxed);
    const float targetThrottle = throttle_.load(std::memory_order_relaxed);
    const float boostVal       = boost_.load(std::memory_order_relaxed);
    const float bovVal         = bovTimer_.load(std::memory_order_relaxed);
    const float targetSlip     = tireSlip_.load(std::memory_order_relaxed);
    const float speedVal       = speedKmh_.load(std::memory_order_relaxed);
    const bool  isMuted        = muted_.load(std::memory_order_relaxed);

    const float hit = pendingImpact_.exchange(0.0f, std::memory_order_relaxed);
    if (hit > 1.2f) {
        thudEnv_ = Clamp(hit / 12.0f, 0.25f, 1.0f);
        thudPhase_ = 0.0f;
    }

    const float invSr = 1.0f / sampleRate_;
    const float muteTarget = isMuted ? 0.0f : 1.0f;
    const float muteStep = 1.0f / (0.012f * sampleRate_); // 12 ms smooth fade

    for (unsigned int i = 0; i < frames; ++i) {
        masterGain_ = MoveToward(masterGain_, muteTarget, muteStep);

        smoothRpm_      += (targetRpm - smoothRpm_) * 0.0025f;
        smoothThrottle_ += (targetThrottle - smoothThrottle_) * 0.003f;
        smoothSlip_     += (targetSlip - smoothSlip_) * 0.004f;

        // 1. 13B-REW Twin-Rotor Wankel Engine
        const float firingHz = (smoothRpm_ / 60.0f) * 2.0f;
        rotaryPhase_ += firingHz * invSr;
        if (rotaryPhase_ >= 1.0f) rotaryPhase_ -= 1.0f;

        brapPhase_ += (firingHz * 0.22f) * invSr;
        if (brapPhase_ >= 1.0f) brapPhase_ -= 1.0f;
        const float idleFactor = Clamp((2200.0f - smoothRpm_) / 1200.0f, 0.0f, 1.0f);
        const float brapMod = 1.0f - idleFactor * 0.36f * (0.5f + 0.5f * std::sin(kTwoPi * brapPhase_));

        const float p = kTwoPi * rotaryPhase_;
        const float h1 = std::sin(p);
        const float h2 = std::sin(2.0f * p + 0.3f) * 0.65f;
        const float h3 = std::sin(3.0f * p + 0.7f) * (0.48f + 0.25f * smoothThrottle_);
        const float h5 = std::sin(5.0f * p) * (0.22f + 0.28f * Clamp((smoothRpm_ - 3500.0f) / 5000.0f, 0.0f, 1.0f));
        const float sawBite = (2.0f * rotaryPhase_ - 1.0f) * (0.18f + 0.22f * smoothThrottle_);

        float rawEngine = (h1 + h2 + h3 + h5 + sawBite) * 0.34f * brapMod;
        rawEngine = std::tanh(rawEngine * (1.2f + 1.1f * smoothThrottle_));
        const float lpAlpha = Clamp(0.14f + (smoothRpm_ / 9000.0f) * 0.45f + smoothThrottle_ * 0.2f, 0.1f, 0.85f);
        engLp_ += lpAlpha * (rawEngine - engLp_);
        const float engineGain = 0.22f + 0.20f * smoothThrottle_ + 0.10f * Clamp(smoothRpm_ / 8500.0f, 0.0f, 1.0f);
        float sample = engLp_ * engineGain;

        // 2. Twin-Turbo Spool Whine + Lift-Off Blow-Off Valve Flutter
        const float turboHz = 1650.0f + boostVal * 2700.0f;
        turboPhase_ += turboHz * invSr;
        if (turboPhase_ >= 1.0f) turboPhase_ -= 1.0f;
        sample += std::sin(kTwoPi * turboPhase_) * boostVal * 0.035f;

        if (bovVal > 0.01f) {
            bovPhase_ += 24.0f * invSr;
            if (bovPhase_ >= 1.0f) bovPhase_ -= 1.0f;
            const float pulse = std::max(0.0f, std::sin(kTwoPi * bovPhase_));
            sample += NextNoise() * pulse * bovVal * 0.11f;
        }

        // 3. Tire Screech on Garage Concrete (Dual Resonant Bandpass Noise)
        if (smoothSlip_ > 0.02f) {
            const float n = NextNoise();
            const float f1 = Clamp((820.0f + speedVal * 4.2f + smoothSlip_ * 160.0f) * invSr * kTwoPi, 0.05f, 0.9f);
            const float f2 = Clamp((1680.0f + speedVal * 6.5f) * invSr * kTwoPi, 0.08f, 1.1f);
            const float q1 = 0.14f;
            const float q2 = 0.18f;

            bp1Low_ += f1 * bp1Band_;
            float hp1 = n - bp1Low_ - q1 * bp1Band_;
            bp1Band_ += f1 * hp1;

            bp2Low_ += f2 * bp2Band_;
            float hp2 = n - bp2Low_ - q2 * bp2Band_;
            bp2Band_ += f2 * hp2;

            const float screech = std::tanh((bp1Band_ * 0.65f + bp2Band_ * 0.45f) * 1.4f);
            sample += screech * smoothSlip_ * 0.24f;
        }

        // 4. Concrete Wall / Pillar Impact Thud
        if (thudEnv_ > 0.001f) {
            const float thudHz = 42.0f + 78.0f * thudEnv_;
            thudPhase_ += thudHz * invSr;
            if (thudPhase_ >= 1.0f) thudPhase_ -= 1.0f;
            const float thud = (std::sin(kTwoPi * thudPhase_) * 0.78f + NextNoise() * 0.22f) * thudEnv_;
            sample += thud * 0.45f;
            thudEnv_ *= std::exp(-16.0f * invSr);
        }

        outBuffer[i] = Clamp(sample * masterGain_, -0.95f, 0.95f);
    }
}

} // namespace rx7

```

### `src/hud_layout.hpp`

```cpp
#pragma once

namespace rx7 {

struct RectF {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;

    float Right() const { return x + w; }
    float Bottom() const { return y + h; }

    bool Contains(float px, float py) const {
        return px >= x && px <= Right() && py >= y && py <= Bottom();
    }

    bool Overlaps(const RectF& other) const {
        return x < other.Right() && Right() > other.x &&
               y < other.Bottom() && Bottom() > other.y;
    }
};

struct HudLayout {
    float scale = 1.0f;
    bool narrowMode = false;
    bool compactMode = false;
    bool showControlsPanel = true;
    bool showWeightBall = true;

    RectF scorePanel;
    RectF muteButton;
    RectF telemetryPanel;
    RectF controlsPanel;
    RectF driftBanner;

    int fontTitle = 22;
    int fontBody = 16;
    int fontSmall = 13;
};

HudLayout ComputeHudLayout(int screenW, int screenH);

} // namespace rx7

```

### `src/hud_layout.cpp`

```cpp
#include "hud_layout.hpp"
#include "math_types.hpp"

#include <algorithm>
#include <cmath>

namespace rx7 {

HudLayout ComputeHudLayout(int screenW, int screenH) {
    const float w = static_cast<float>(std::max(screenW, 320));
    const float h = static_cast<float>(std::max(screenH, 240));

    HudLayout layout;
    layout.scale = Clamp(std::min(w / 1280.0f, h / 720.0f), 0.52f, 1.30f);
    layout.narrowMode = (w < 640.0f);
    layout.compactMode = (!layout.narrowMode && w < 900.0f);

    const float pad = std::round(Clamp(14.0f * layout.scale, 8.0f, 20.0f));
    const float gap = std::round(Clamp(10.0f * layout.scale, 6.0f, 14.0f));

    layout.fontTitle = std::max(14, static_cast<int>(std::round(24.0f * layout.scale)));
    layout.fontBody  = std::max(11, static_cast<int>(std::round(16.0f * layout.scale)));
    layout.fontSmall = std::max(10, static_cast<int>(std::round(13.0f * layout.scale)));

    // Top Row: Score panel (left) + Clickable Mute pill (right)
    const float muteW = std::round(Clamp(156.0f * layout.scale, 108.0f, 200.0f));
    const float muteH = std::round(Clamp(38.0f * layout.scale, 28.0f, 48.0f));
    layout.muteButton = {w - pad - muteW, pad, muteW, muteH};

    const float maxScoreW = std::max(140.0f, layout.muteButton.x - pad - gap);
    const float desiredScoreW = std::round(Clamp(275.0f * layout.scale, 165.0f, 340.0f));
    const float scoreW = std::min(desiredScoreW, maxScoreW);
    const float scoreH = std::round(Clamp((layout.narrowMode ? 76.0f : 92.0f) * layout.scale, 62.0f, 118.0f));
    layout.scorePanel = {pad, pad, scoreW, scoreH};

    // Bottom Row: Telemetry (right) + Controls Legend (left or compact strip)
    const float teleH = std::round(Clamp((layout.narrowMode ? 96.0f : 122.0f) * layout.scale, 76.0f, 152.0f));
    const float desiredTeleW = std::round(Clamp((layout.narrowMode ? 245.0f : 315.0f) * layout.scale, 190.0f, 390.0f));
    const float teleW = std::min(desiredTeleW, w - 2.0f * pad);
    layout.telemetryPanel = {w - pad - teleW, h - pad - teleH, teleW, teleH};

    layout.showWeightBall = (teleW >= 225.0f && teleH >= 86.0f);

    const float availLeftW = layout.telemetryPanel.x - pad - gap;
    const float availVertGap = layout.telemetryPanel.y - layout.scorePanel.Bottom() - 2.0f * gap;

    if (availLeftW >= 185.0f) {
        const float ctrlW = std::min(std::round(Clamp(320.0f * layout.scale, 185.0f, 380.0f)), availLeftW);
        const float ctrlH = std::min(std::round(Clamp(88.0f * layout.scale, 60.0f, 110.0f)), teleH);
        layout.controlsPanel = {pad, h - pad - ctrlH, ctrlW, ctrlH};
        layout.showControlsPanel = true;
    } else if (availVertGap >= 46.0f) {
        const float ctrlH = std::round(Clamp(30.0f * layout.scale, 24.0f, 34.0f));
        const float ctrlW = w - 2.0f * pad;
        layout.controlsPanel = {pad, layout.telemetryPanel.y - gap - ctrlH, ctrlW, ctrlH};
        layout.showControlsPanel = true;
    } else {
        layout.controlsPanel = {0.0f, 0.0f, 0.0f, 0.0f};
        layout.showControlsPanel = false;
    }

    // Center-top live drift banner (sits strictly below top row, above bottom row)
    const float topClear = std::max(layout.scorePanel.Bottom(), layout.muteButton.Bottom()) + gap;
    const float bottomClear = (layout.showControlsPanel && layout.controlsPanel.y < layout.telemetryPanel.y)
        ? layout.controlsPanel.y - gap
        : layout.telemetryPanel.y - gap;
    const float bannerW = std::min(std::round(Clamp(270.0f * layout.scale, 170.0f, 330.0f)), w - 2.0f * pad);
    const float bannerH = std::round(Clamp(44.0f * layout.scale, 30.0f, 54.0f));
    if (topClear + bannerH <= bottomClear) {
        layout.driftBanner = {(w - bannerW) * 0.5f, topClear, bannerW, bannerH};
    } else {
        layout.driftBanner = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    return layout;
}

} // namespace rx7

```

### `src/renderer.hpp`

```cpp
#pragma once

#include "car_physics.hpp"
#include "garage.hpp"
#include "hud_layout.hpp"

#include "raylib.h"

namespace rx7 {

enum class CameraMode {
    Chase = 0,
    LowDrift = 1,
    Hood = 2
};

class GameRenderer {
public:
    GameRenderer();

    void ResetCamera(const CarState& car);
    void CycleCameraMode();
    CameraMode CurrentCameraMode() const { return camMode_; }

    void UpdateCamera(float dt, const CarState& car, const TokyoGarage& garage);
    void DrawWorld(const Rx7Simulation& sim, const TokyoGarage& garage);
    void DrawHud(const Rx7Simulation& sim, const HudLayout& layout, bool isMuted);

private:
    void DrawGarageEnvironment(const TokyoGarage& garage);
    void DrawRx7Model(const CarState& car);
    void DrawSkidsAndSmoke(const Rx7Simulation& sim);

    Camera3D camera_{};
    CameraMode camMode_ = CameraMode::Chase;
    float smoothCamYaw_ = 0.0f;
    Vector3 smoothCamPos_{0.0f, 2.5f, 0.0f};
    Vector3 smoothCamTarget_{0.0f, 0.8f, 0.0f};
};

} // namespace rx7

```

### `src/renderer.cpp`

```cpp
#include "renderer.hpp"

#include "rlgl.h"
#include <cmath>
#include <cstdio>

namespace rx7 {

namespace {

Color WithAlpha(Color c, unsigned char a) {
    return Color{c.r, c.g, c.b, a};
}

void DrawWheelAssembly(float x, float y, float z, float steerDeg, float spinDeg, bool isFront) {
    rlPushMatrix();
    rlTranslatef(x, y, z);
    if (isFront) {
        rlRotatef(steerDeg, 0.0f, 1.0f, 0.0f);
    }
    rlRotatef(spinDeg, 0.0f, 0.0f, 1.0f);

    rlPushMatrix();
    rlRotatef(90.0f, 1.0f, 0.0f, 0.0f);
    DrawCylinder(Vector3{0.0f, -0.14f, 0.0f}, 0.315f, 0.315f, 0.28f, 16, Color{24, 25, 29, 255});
    DrawCylinder(Vector3{0.0f, -0.148f, 0.0f}, 0.21f, 0.21f, 0.296f, 12, Color{192, 152, 82, 255});
    rlPopMatrix();

    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 0.36f, 0.055f, 0.305f, Color{42, 44, 52, 255});
    rlPopMatrix();
}

} // namespace

GameRenderer::GameRenderer() {
    camera_.up = Vector3{0.0f, 1.0f, 0.0f};
    camera_.fovy = 56.0f;
    camera_.projection = CAMERA_PERSPECTIVE;
}

void GameRenderer::CycleCameraMode() {
    int next = (static_cast<int>(camMode_) + 1) % 3;
    camMode_ = static_cast<CameraMode>(next);
}

void GameRenderer::ResetCamera(const CarState& car) {
    smoothCamYaw_ = car.yaw;
    const float c = std::cos(car.yaw);
    const float s = std::sin(car.yaw);
    smoothCamPos_ = Vector3{car.pos.x - c * 7.2f, 2.35f, car.pos.y - s * 7.2f};
    smoothCamTarget_ = Vector3{car.pos.x + c * 2.5f, 0.85f, car.pos.y + s * 2.5f};
    camera_.position = smoothCamPos_;
    camera_.target = smoothCamTarget_;
}

void GameRenderer::UpdateCamera(float dt, const CarState& car, const TokyoGarage& garage) {
    dt = Clamp(dt, 0.0005f, 0.05f);

    float targetYaw = car.yaw;
    if (car.speedMs > 4.5f && !car.reversing) {
        const float velYaw = std::atan2(car.vel.y, car.vel.x);
        const float diff = WrapAngle(velYaw - car.yaw);
        targetYaw = WrapAngle(car.yaw + diff * 0.45f);
    }

    const float yawDiff = WrapAngle(targetYaw - smoothCamYaw_);
    smoothCamYaw_ = WrapAngle(smoothCamYaw_ + yawDiff * Clamp(dt * 6.5f, 0.0f, 1.0f));

    const float c = std::cos(smoothCamYaw_);
    const float s = std::sin(smoothCamYaw_);
    const float carC = std::cos(car.yaw);
    const float carS = std::sin(car.yaw);

    Vector3 desiredPos{};
    Vector3 desiredTarget{};

    if (camMode_ == CameraMode::Chase) {
        const float dist = 6.9f + Clamp(car.speedKmh / 140.0f, 0.0f, 1.1f);
        desiredPos = Vector3{car.pos.x - c * dist, 2.25f, car.pos.y - s * dist};
        desiredTarget = Vector3{car.pos.x + c * 3.2f, 0.88f, car.pos.y + s * 3.2f};
        camera_.fovy = Lerp(camera_.fovy, 55.0f + Clamp(car.speedKmh * 0.08f, 0.0f, 11.0f), Clamp(dt * 6.0f, 0.0f, 1.0f));
    } else if (camMode_ == CameraMode::LowDrift) {
        const float dist = 5.4f;
        desiredPos = Vector3{car.pos.x - c * dist, 1.38f, car.pos.y - s * dist};
        desiredTarget = Vector3{car.pos.x + c * 4.0f, 0.72f, car.pos.y + s * 4.0f};
        camera_.fovy = Lerp(camera_.fovy, 62.0f, Clamp(dt * 6.0f, 0.0f, 1.0f));
    } else {
        desiredPos = Vector3{car.pos.x + carC * 0.55f, 1.18f, car.pos.y + carS * 0.55f};
        desiredTarget = Vector3{car.pos.x + carC * 12.0f, 0.92f, car.pos.y + carS * 12.0f};
        camera_.fovy = Lerp(camera_.fovy, 64.0f, Clamp(dt * 8.0f, 0.0f, 1.0f));
    }

    const float margin = 0.85f;
    desiredPos.x = Clamp(desiredPos.x, -garage.HalfWidth() + margin, garage.HalfWidth() - margin);
    desiredPos.z = Clamp(desiredPos.z, -garage.HalfLength() + margin, garage.HalfLength() - margin);
    desiredPos.y = Clamp(desiredPos.y, 0.55f, GarageLayers::kCeilingY - 0.65f);

    const float posSmooth = (camMode_ == CameraMode::Hood) ? 28.0f : 10.5f;
    const float t = Clamp(dt * posSmooth, 0.0f, 1.0f);
    smoothCamPos_.x = Lerp(smoothCamPos_.x, desiredPos.x, t);
    smoothCamPos_.y = Lerp(smoothCamPos_.y, desiredPos.y, t);
    smoothCamPos_.z = Lerp(smoothCamPos_.z, desiredPos.z, t);

    smoothCamTarget_.x = Lerp(smoothCamTarget_.x, desiredTarget.x, t);
    smoothCamTarget_.y = Lerp(smoothCamTarget_.y, desiredTarget.y, t);
    smoothCamTarget_.z = Lerp(smoothCamTarget_.z, desiredTarget.z, t);

    float shakeX = 0.0f;
    float shakeY = 0.0f;
    if (car.cameraShake > 0.005f) {
        const float timeNow = static_cast<float>(GetTime());
        shakeX = std::sin(timeNow * 68.0f) * car.cameraShake;
        shakeY = std::cos(timeNow * 83.0f) * car.cameraShake * 0.7f;
    }

    camera_.position = Vector3{smoothCamPos_.x + shakeX, smoothCamPos_.y + shakeY, smoothCamPos_.z};
    camera_.target = smoothCamTarget_;
}

void GameRenderer::DrawWorld(const Rx7Simulation& sim, const TokyoGarage& garage) {
    // Tighten near/far depth clip planes before 3D mode to eliminate distant z-fighting
    rlSetClipPlanes(GarageLayers::kClipNear, GarageLayers::kClipFar);

    ClearBackground(Color{11, 14, 24, 255}); // Midnight Tokyo skyline backdrop

    BeginMode3D(camera_);
    DrawGarageEnvironment(garage);
    DrawSkidsAndSmoke(sim);
    DrawRx7Model(sim.State());
    EndMode3D();
}

void GameRenderer::DrawGarageEnvironment(const TokyoGarage& garage) {
    const float w = garage.HalfWidth() * 2.0f;
    const float l = garage.HalfLength() * 2.0f;

    // 1. Concrete deck floor (strictly at kFloorY = 0.000)
    DrawPlane(Vector3{0.0f, GarageLayers::kFloorY, 0.0f}, Vector2{w, l}, Color{45, 48, 54, 255});

    const Color jointCol{37, 40, 46, 255};
    for (float x = -garage.HalfWidth() + 4.0f; x < garage.HalfWidth(); x += 8.0f) {
        DrawLine3D(Vector3{x, 0.006f, -garage.HalfLength()}, Vector3{x, 0.006f, garage.HalfLength()}, jointCol);
    }
    for (float z = -garage.HalfLength() + 4.0f; z < garage.HalfLength(); z += 8.0f) {
        DrawLine3D(Vector3{-garage.HalfWidth(), 0.006f, z}, Vector3{garage.HalfWidth(), 0.006f, z}, jointCol);
    }

    // 2. Painted Japanese parking markings & drift lanes (strictly at kMarkingY = 0.014)
    for (const ParkingMarking& m : garage.Markings()) {
        const Color col = m.isAccentYellow ? Color{226, 178, 44, 255} : Color{186, 192, 202, 255};
        DrawCube(Vector3{m.center.x, GarageLayers::kMarkingY, m.center.y}, m.size.x, 0.006f, m.size.y, col);
    }

    // 3. Perimeter concrete parapets with non-coplanar red/white safety stripes
    const float hw = garage.HalfWidth();
    const float hl = garage.HalfLength();
    const float wh = GarageLayers::kWallHeight;
    const float wallThick = 0.65f;
    const Color wallCol{64, 68, 76, 255};
    const Color wallTopCol{84, 88, 96, 255};

    DrawCube(Vector3{0.0f, wh * 0.5f, -hl - wallThick * 0.5f}, w + wallThick * 2.0f, wh, wallThick, wallCol);
    DrawCube(Vector3{0.0f, wh * 0.5f,  hl + wallThick * 0.5f}, w + wallThick * 2.0f, wh, wallThick, wallCol);
    DrawCube(Vector3{-hw - wallThick * 0.5f, wh * 0.5f, 0.0f}, wallThick, wh, l, wallCol);
    DrawCube(Vector3{ hw + wallThick * 0.5f, wh * 0.5f, 0.0f}, wallThick, wh, l, wallCol);

    DrawCube(Vector3{0.0f, wh + 0.05f, -hl - wallThick * 0.5f}, w + wallThick * 2.0f, 0.10f, wallThick + 0.08f, wallTopCol);
    DrawCube(Vector3{0.0f, wh + 0.05f,  hl + wallThick * 0.5f}, w + wallThick * 2.0f, 0.10f, wallThick + 0.08f, wallTopCol);
    DrawCube(Vector3{-hw - wallThick * 0.5f, wh + 0.05f, 0.0f}, wallThick + 0.08f, 0.10f, l, wallTopCol);
    DrawCube(Vector3{ hw + wallThick * 0.5f, wh + 0.05f, 0.0f}, wallThick + 0.08f, 0.10f, l, wallTopCol);

    const float so = GarageLayers::kStripeOutset;
    for (float x = -hw + 2.0f; x < hw - 1.5f; x += 4.0f) {
        const Color stripe = (static_cast<int>(std::floor((x + 100.0f) / 4.0f)) % 2 == 0)
            ? Color{208, 48, 56, 255} : Color{225, 228, 232, 255};
        DrawCube(Vector3{x, 0.55f, -hl + so}, 3.6f, 0.22f, 0.02f, stripe);
        DrawCube(Vector3{x, 0.55f,  hl - so}, 3.6f, 0.22f, 0.02f, stripe);
    }
    for (float z = -hl + 2.0f; z < hl - 1.5f; z += 4.0f) {
        const Color stripe = (static_cast<int>(std::floor((z + 100.0f) / 4.0f)) % 2 == 0)
            ? Color{208, 48, 56, 255} : Color{225, 228, 232, 255};
        DrawCube(Vector3{-hw + so, 0.55f, z}, 0.02f, 0.22f, 3.6f, stripe);
        DrawCube(Vector3{ hw - so, 0.55f, z}, 0.02f, 0.22f, 3.6f, stripe);
    }

    // Distant Tokyo skyline neon towers visible above the open parking deck parapet
    const struct Tower { float x, z, w, h; Color c; } towers[] = {
        {-65.0f, -58.0f, 10.0f, 38.0f, Color{24, 30, 52, 255}},
        {-32.0f, -64.0f, 14.0f, 52.0f, Color{28, 26, 48, 255}},
        {  8.0f, -62.0f, 12.0f, 44.0f, Color{20, 34, 54, 255}},
        { 46.0f, -60.0f, 15.0f, 58.0f, Color{30, 24, 46, 255}},
        { 72.0f,  -8.0f, 12.0f, 48.0f, Color{22, 30, 50, 255}},
        { 74.0f,  26.0f, 11.0f, 36.0f, Color{26, 26, 44, 255}},
        {-74.0f,  10.0f, 13.0f, 46.0f, Color{24, 28, 48, 255}},
    };
    for (const auto& t : towers) {
        DrawCube(Vector3{t.x, t.h * 0.5f - 8.0f, t.z}, t.w, t.h, t.w, t.c);
        DrawCube(Vector3{t.x, t.h - 8.5f, t.z}, t.w + 0.3f, 0.65f, t.w + 0.3f, Color{235, 58, 96, 255});
    }

    // 4. Concrete structural pillars & median islands (with non-coplanar hazard collars)
    for (const BoxObstacle& obs : garage.Obstacles()) {
        const float sx = obs.halfSize.x * 2.0f;
        const float sz = obs.halfSize.y * 2.0f;

        if (obs.isPillar) {
            DrawCube(Vector3{obs.center.x, GarageLayers::kCurbHeight * 0.5f, obs.center.y},
                     sx + 0.32f, GarageLayers::kCurbHeight, sz + 0.32f, Color{92, 96, 104, 255});
            DrawCube(Vector3{obs.center.x, obs.height * 0.5f, obs.center.y},
                     sx, obs.height, sz, Color{78, 82, 90, 255});

            const float bx = sx + GarageLayers::kStripeOutset * 2.0f;
            const float bz = sz + GarageLayers::kStripeOutset * 2.0f;
            DrawCube(Vector3{obs.center.x, 0.95f, obs.center.y}, bx, 0.55f, bz, Color{234, 184, 34, 255});
            DrawCube(Vector3{obs.center.x, 1.32f, obs.center.y}, bx + 0.01f, 0.16f, bz + 0.01f, Color{30, 32, 36, 255});
            DrawCube(Vector3{obs.center.x, 0.58f, obs.center.y}, bx + 0.01f, 0.16f, bz + 0.01f, Color{30, 32, 36, 255});

            DrawCube(Vector3{obs.center.x, obs.height - 0.28f, obs.center.y},
                     sx + 0.45f, 0.48f, sz + 0.45f, Color{62, 66, 74, 255});
        } else {
            DrawCube(Vector3{obs.center.x, obs.height * 0.5f, obs.center.y},
                     sx, obs.height, sz, Color{88, 92, 98, 255});
            DrawCube(Vector3{obs.center.x, obs.height + 0.02f, obs.center.y},
                     sx - 0.12f, 0.04f, sz - 0.12f, Color{226, 176, 36, 255});
        }
    }

    // 5. Overhead concrete ceiling slab, ribs, and fluorescent strip fixtures
    DrawCube(Vector3{0.0f, GarageLayers::kCeilingY + 0.22f, 0.0f}, w + 1.0f, 0.36f, l + 1.0f, Color{36, 39, 46, 255});

    for (float x = -32.0f; x <= 32.0f; x += 16.0f) {
        DrawCube(Vector3{x, GarageLayers::kCeilingY - 0.16f, 0.0f}, 0.65f, 0.34f, l, Color{52, 56, 64, 255});
    }

    for (const CeilingLight& light : garage.Lights()) {
        const Color tubeCol = light.warmTint ? Color{255, 244, 224, 255} : Color{216, 242, 255, 255};
        DrawCube(Vector3{light.pos.x, GarageLayers::kCeilingY - 0.06f, light.pos.y},
                 light.length + 0.2f, 0.08f, 0.36f, Color{48, 52, 60, 255});
        DrawCube(Vector3{light.pos.x, GarageLayers::kCeilingY - 0.13f, light.pos.y},
                 light.length, 0.05f, 0.22f, tubeCol);
    }
}

void GameRenderer::DrawSkidsAndSmoke(const Rx7Simulation& sim) {
    for (const SkidSegment& seg : sim.Skids()) {
        const unsigned char a = static_cast<unsigned char>(Clamp(seg.alpha * 195.0f, 20.0f, 200.0f));
        const Color col{14, 15, 18, a};
        const Vec2 dir = seg.end - seg.start;
        const float len = Length(dir);
        if (len < 0.02f) continue;

        const Vec2 mid = (seg.start + seg.end) * 0.5f;
        const float angleDeg = -std::atan2(dir.y, dir.x) * kRadToDeg;

        rlPushMatrix();
        rlTranslatef(mid.x, GarageLayers::kSkidY, mid.y);
        rlRotatef(angleDeg, 0.0f, 1.0f, 0.0f);
        DrawCube(Vector3{0.0f, 0.0f, 0.0f}, len + 0.06f, 0.004f, 0.24f, col);
        rlPopMatrix();
    }

    for (const SmokePuff& p : sim.Smoke()) {
        const float frac = Clamp(p.life / p.maxLife, 0.0f, 1.0f);
        const unsigned char a = static_cast<unsigned char>(frac * 115.0f);
        DrawSphere(Vector3{p.pos.x, p.pos.y, p.pos.z}, p.radius, Color{215, 222, 232, a});
    }
}

void GameRenderer::DrawRx7Model(const CarState& car) {
    rlPushMatrix();
    rlTranslatef(car.pos.x, 0.001f, car.pos.y);
    rlRotatef(-car.yaw * kRadToDeg, 0.0f, 1.0f, 0.0f);

    // Subtle dark underbody shadow cleanly above skidmarks
    DrawCube(Vector3{0.0f, 0.032f, 0.0f}, 4.18f, 0.004f, 1.72f, Color{8, 9, 12, 165});

    // Wheels stay grounded while chassis pitches & rolls above them
    const float halfWb = Rx7Simulation::kWheelbase * 0.50f;
    const float halfTr = Rx7Simulation::kTrackWidth * 0.50f;
    const float steerDeg = -car.steerAngle * kRadToDeg;
    const float spinDeg = -car.wheelSpin * kRadToDeg;

    DrawWheelAssembly( halfWb, 0.315f, -halfTr, steerDeg, spinDeg, true);
    DrawWheelAssembly( halfWb, 0.315f,  halfTr, steerDeg, spinDeg, true);
    DrawWheelAssembly(-halfWb, 0.315f, -halfTr, 0.0f,     spinDeg, false);
    DrawWheelAssembly(-halfWb, 0.315f,  halfTr, 0.0f,     spinDeg, false);

    // Suspended Mazda RX-7 (FD3S) Body — tilts with live weight transfer pitch & roll
    rlPushMatrix();
    rlTranslatef(0.0f, 0.42f, 0.0f);
    rlRotatef(car.pitchRad * kRadToDeg, 0.0f, 0.0f, 1.0f);
    rlRotatef(car.rollRad * kRadToDeg,  1.0f, 0.0f, 0.0f);

    const bool hitFlash = car.impactFlashTimer > 0.05f;
    const Color bodyMain   = hitFlash ? Color{245, 92, 68, 255}  : Color{244, 198, 28, 255};
    const Color bodyShade  = hitFlash ? Color{198, 62, 46, 255}  : Color{206, 160, 18, 255};
    const Color carbonDark = Color{24, 26, 32, 255};
    const Color glassTint  = Color{26, 36, 48, 235};

    DrawCube(Vector3{0.0f, 0.16f, 0.0f}, 4.18f, 0.42f, 1.72f, bodyMain);
    DrawCube(Vector3{ 2.02f, -0.05f, 0.0f}, 0.32f, 0.07f, 1.74f, carbonDark);
    DrawCube(Vector3{ 0.00f, -0.05f, 0.0f}, 2.45f, 0.06f, 1.76f, carbonDark);
    DrawCube(Vector3{-1.98f, -0.02f, 0.0f}, 0.28f, 0.14f, 1.56f, carbonDark);

    // Sculpted low FD wedge hood + twin vents
    rlPushMatrix();
    rlTranslatef(1.08f, 0.38f, 0.0f);
    rlRotatef(-6.5f, 0.0f, 0.0f, 1.0f);
    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 1.78f, 0.20f, 1.56f, bodyMain);
    DrawCube(Vector3{0.10f, 0.108f, -0.34f}, 0.46f, 0.02f, 0.24f, carbonDark);
    DrawCube(Vector3{0.10f, 0.108f,  0.34f}, 0.46f, 0.02f, 0.24f, carbonDark);
    rlPopMatrix();

    // Signature FD3S Pop-Up Headlights
    for (float side : {-0.54f, 0.54f}) {
        DrawCube(Vector3{1.62f, 0.44f, side}, 0.30f, 0.18f, 0.34f, bodyShade);
        DrawCube(Vector3{1.78f, 0.44f, side}, 0.04f, 0.12f, 0.26f, Color{245, 250, 255, 255});
    }
    DrawCube(Vector3{2.10f, 0.15f, -0.58f}, 0.03f, 0.08f, 0.30f, Color{255, 198, 72, 255});
    DrawCube(Vector3{2.10f, 0.15f,  0.58f}, 0.03f, 0.08f, 0.30f, Color{255, 198, 72, 255});
    DrawCube(Vector3{2.10f, 0.08f, 0.0f}, 0.04f, 0.18f, 0.78f, Color{20, 22, 26, 255});

    // Double-bubble curved cabin greenhouse
    DrawCube(Vector3{-0.22f, 0.62f, 0.0f}, 1.65f, 0.44f, 1.32f, glassTint);
    DrawCube(Vector3{-0.26f, 0.85f, 0.0f}, 1.18f, 0.07f, 1.24f, bodyMain);
    rlPushMatrix();
    rlTranslatef(0.56f, 0.61f, 0.0f);
    rlRotatef(-34.0f, 0.0f, 0.0f, 1.0f);
    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 0.72f, 0.06f, 1.28f, glassTint);
    rlPopMatrix();
    rlPushMatrix();
    rlTranslatef(-1.12f, 0.60f, 0.0f);
    rlRotatef(26.0f, 0.0f, 0.0f, 1.0f);
    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 0.96f, 0.06f, 1.28f, glassTint);
    rlPopMatrix();

    // Signature FD3S rear wing
    DrawCube(Vector3{-1.82f, 0.60f, -0.66f}, 0.24f, 0.34f, 0.08f, bodyShade);
    DrawCube(Vector3{-1.82f, 0.60f,  0.66f}, 0.24f, 0.34f, 0.08f, bodyShade);
    DrawCube(Vector3{-1.88f, 0.76f,  0.00f}, 0.30f, 0.07f, 1.66f, bodyMain);

    // Smoked FD3S rear taillight bar & brake lights
    DrawCube(Vector3{-2.10f, 0.25f, 0.0f}, 0.04f, 0.16f, 1.54f, Color{34, 16, 20, 255});
    const Color tailGlow = car.brakeLightsOn ? Color{255, 36, 36, 255} : Color{175, 24, 30, 255};
    DrawCube(Vector3{-2.125f, 0.25f, -0.52f}, 0.02f, 0.11f, 0.38f, tailGlow);
    DrawCube(Vector3{-2.125f, 0.25f,  0.52f}, 0.02f, 0.11f, 0.38f, tailGlow);

    // Titanium exhaust + lift-off rotary backfire flame
    DrawCube(Vector3{-2.14f, -0.02f, 0.44f}, 0.22f, 0.11f, 0.12f, Color{155, 164, 178, 255});
    if (car.backfireTimer > 0.02f) {
        const float flameLen = 0.38f + car.backfireTimer * 1.4f;
        DrawCube(Vector3{-2.28f - flameLen * 0.5f, -0.02f, 0.44f}, flameLen, 0.14f, 0.14f, Color{255, 138, 36, 230});
        DrawCube(Vector3{-2.24f - flameLen * 0.25f, -0.02f, 0.44f}, flameLen * 0.5f, 0.09f, 0.09f, Color{110, 196, 255, 245});
    }

    rlPopMatrix();
    rlPopMatrix();
}

void GameRenderer::DrawHud(const Rx7Simulation& sim, const HudLayout& layout, bool isMuted) {
    const CarState& car = sim.State();
    const Color panelBg{12, 16, 24, 208};
    const Color panelBorder{74, 88, 114, 210};
    const Color accentYellow{244, 198, 28, 255};
    const Color accentCyan{78, 214, 242, 255};
    const Color accentRed{242, 68, 76, 255};

    auto drawPanel = [&](const RectF& r, Color border) {
        if (r.w <= 1.0f || r.h <= 1.0f) return;
        DrawRectangleRounded(Rectangle{r.x, r.y, r.w, r.h}, 0.14f, 6, panelBg);
        DrawRectangleRoundedLinesEx(Rectangle{r.x, r.y, r.w, r.h}, 0.14f, 6, 1.5f, border);
    };

    // 1. Score Panel (Top-Left)
    drawPanel(layout.scorePanel, car.isDrifting ? accentYellow : panelBorder);
    {
        const float x = layout.scorePanel.x + 10.0f * layout.scale;
        const float y = layout.scorePanel.y + 8.0f * layout.scale;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "SCORE  %.0f", car.totalScore);
        DrawText(buf, static_cast<int>(x), static_cast<int>(y), layout.fontBody, RAYWHITE);

        std::snprintf(buf, sizeof(buf), "BEST   %.0f", car.bestDriftScore);
        DrawText(buf, static_cast<int>(x), static_cast<int>(y + layout.fontBody + 4), layout.fontSmall, Color{176, 186, 204, 255});

        const char* camLabel = (camMode_ == CameraMode::Chase) ? "CAM: CHASE"
                             : (camMode_ == CameraMode::LowDrift) ? "CAM: DRIFT" : "CAM: HOOD";
        DrawText(camLabel, static_cast<int>(x), static_cast<int>(y + layout.fontBody + layout.fontSmall + 10), layout.fontSmall, accentCyan);
    }

    // 2. Clickable Mute Pill (Top-Right)
    const Color muteBorder = isMuted ? accentRed : accentCyan;
    drawPanel(layout.muteButton, muteBorder);
    {
        const char* txt = isMuted ? "[M] MUTED" : "[M] AUDIO ON";
        const int tw = MeasureText(txt, layout.fontSmall);
        const int tx = static_cast<int>(layout.muteButton.x + (layout.muteButton.w - tw) * 0.5f);
        const int ty = static_cast<int>(layout.muteButton.y + (layout.muteButton.h - layout.fontSmall) * 0.5f);
        DrawText(txt, tx, ty, layout.fontSmall, isMuted ? accentRed : RAYWHITE);
    }

    // 3. Active Drift Combo Banner (Center-Top)
    if ((car.isDrifting || car.currentDriftScore > 1.0f) && layout.driftBanner.w > 1.0f) {
        drawPanel(layout.driftBanner, car.pillarProximityActive ? accentCyan : accentYellow);
        char buf[80];
        if (car.pillarProximityActive) {
            std::snprintf(buf, sizeof(buf), "+%.0f  x%.1f  PILLAR CLIP!", car.currentDriftScore, car.comboMultiplier);
        } else {
            std::snprintf(buf, sizeof(buf), "DRIFT +%.0f  x%.1f  (%.0f deg)",
                          car.currentDriftScore, car.comboMultiplier, std::fabs(car.slipAngleDeg));
        }
        const int tw = MeasureText(buf, layout.fontSmall);
        const int tx = static_cast<int>(layout.driftBanner.x + (layout.driftBanner.w - tw) * 0.5f);
        const int ty = static_cast<int>(layout.driftBanner.y + (layout.driftBanner.h - layout.fontSmall) * 0.5f);
        DrawText(buf, tx, ty, layout.fontSmall, car.pillarProximityActive ? accentCyan : accentYellow);
    }

    // 4. Telemetry Panel (Bottom-Right): Speed, Gear, 13B-REW Tach, Weight G-Ball
    drawPanel(layout.telemetryPanel, panelBorder);
    {
        const float px = layout.telemetryPanel.x + 12.0f * layout.scale;
        const float py = layout.telemetryPanel.y + 10.0f * layout.scale;

        char speedBuf[32];
        std::snprintf(speedBuf, sizeof(speedBuf), "%3.0f km/h", car.speedKmh);
        DrawText(speedBuf, static_cast<int>(px), static_cast<int>(py), layout.fontTitle, RAYWHITE);

        char gearBuf[24];
        if (car.gear < 0) std::snprintf(gearBuf, sizeof(gearBuf), "GEAR R");
        else              std::snprintf(gearBuf, sizeof(gearBuf), "GEAR %d", car.gear);
        DrawText(gearBuf, static_cast<int>(px), static_cast<int>(py + layout.fontTitle + 4), layout.fontSmall, accentYellow);

        const float barW = layout.showWeightBall
            ? (layout.telemetryPanel.w - 94.0f * layout.scale)
            : (layout.telemetryPanel.w - 24.0f * layout.scale);
        const float barH = std::max(8.0f, 12.0f * layout.scale);
        const float barY = layout.telemetryPanel.Bottom() - barH - 12.0f * layout.scale;
        const float rpmFrac = Clamp(car.rpm / 8600.0f, 0.0f, 1.0f);

        DrawRectangle(static_cast<int>(px), static_cast<int>(barY), static_cast<int>(barW), static_cast<int>(barH), Color{34, 38, 48, 255});
        const Color rpmCol = (car.rpm > 7400.0f) ? accentRed : (car.rpm > 5600.0f ? accentYellow : accentCyan);
        DrawRectangle(static_cast<int>(px), static_cast<int>(barY), static_cast<int>(barW * rpmFrac), static_cast<int>(barH), rpmCol);

        char rpmTxt[32];
        std::snprintf(rpmTxt, sizeof(rpmTxt), "13B-REW  %.0f RPM", car.rpm);
        DrawText(rpmTxt, static_cast<int>(px), static_cast<int>(barY - layout.fontSmall - 3), layout.fontSmall, Color{190, 200, 215, 255});

        if (layout.showWeightBall) {
            const float radius = Clamp(26.0f * layout.scale, 18.0f, 34.0f);
            const float cx = layout.telemetryPanel.Right() - radius - 14.0f * layout.scale;
            const float cy = layout.telemetryPanel.y + layout.telemetryPanel.h * 0.50f;

            DrawCircleLines(static_cast<int>(cx), static_cast<int>(cy), radius, Color{95, 108, 132, 220});
            DrawLine(static_cast<int>(cx - radius), static_cast<int>(cy), static_cast<int>(cx + radius), static_cast<int>(cy), Color{64, 72, 92, 180});
            DrawLine(static_cast<int>(cx), static_cast<int>(cy - radius), static_cast<int>(cx), static_cast<int>(cy + radius), Color{64, 72, 92, 180});

            const float gx = Clamp((car.rightLoadFrac - 0.50f) / 0.28f, -1.0f, 1.0f);
            const float gy = Clamp(-(car.frontLoadFrac - 0.50f) / 0.24f, -1.0f, 1.0f);
            DrawCircle(static_cast<int>(cx + gx * (radius - 4.0f)),
                       static_cast<int>(cy + gy * (radius - 4.0f)),
                       std::max(3.5f, 4.5f * layout.scale),
                       accentYellow);
            DrawText("WT", static_cast<int>(cx - 8), static_cast<int>(cy - radius - layout.fontSmall - 1), layout.fontSmall, Color{150, 162, 182, 255});
        }
    }

    // 5. Responsive Controls Legend
    if (layout.showControlsPanel && layout.controlsPanel.w > 1.0f) {
        drawPanel(layout.controlsPanel, WithAlpha(panelBorder, 175));
        const float x = layout.controlsPanel.x + 10.0f * layout.scale;
        const float y = layout.controlsPanel.y + 8.0f * layout.scale;

        if (layout.narrowMode) {
            DrawText("WASD/Arr: Drive | Space: Drift | R: Reset | C: Cam | M: Mute",
                     static_cast<int>(x),
                     static_cast<int>(layout.controlsPanel.y + (layout.controlsPanel.h - layout.fontSmall) * 0.5f),
                     layout.fontSmall,
                     Color{208, 216, 228, 255});
        } else {
            DrawText("W/S or Up/Down : Throttle / Brake", static_cast<int>(x), static_cast<int>(y), layout.fontSmall, RAYWHITE);
            DrawText("A/D or Left/Right : Steer  |  Space : Handbrake", static_cast<int>(x), static_cast<int>(y + layout.fontSmall + 4), layout.fontSmall, RAYWHITE);
            DrawText("R : Restart  |  C : Camera  |  M : Mute Audio", static_cast<int>(x), static_cast<int>(y + (layout.fontSmall + 4) * 2), layout.fontSmall, accentCyan);
        }
    }
}

} // namespace rx7

```

### `src/main.cpp`

```cpp
#include "audio_synth.hpp"
#include "car_physics.hpp"
#include "garage.hpp"
#include "hud_layout.hpp"
#include "renderer.hpp"

#include "raylib.h"
#include <algorithm>

namespace {

rx7::AudioSynth* gAudioSynth = nullptr;

void RotaryAudioCallback(void* bufferData, unsigned int frames) {
    if (gAudioSynth && bufferData) {
        gAudioSynth->RenderMonoFloat(static_cast<float*>(bufferData), frames);
    }
}

rx7::ControlInput PollControls() {
    rx7::ControlInput in;
    if (IsKeyDown(KEY_W) || IsKeyDown(KEY_UP))    in.throttle = 1.0f;
    if (IsKeyDown(KEY_S) || IsKeyDown(KEY_DOWN))  in.brake = 1.0f;
    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT))  in.steer -= 1.0f;
    if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) in.steer += 1.0f;
    in.handbrake = IsKeyDown(KEY_SPACE);
    return in;
}

} // namespace

int main() {
    // Enable resizable window, 4x MSAA anti-aliasing, and VSync to prevent shimmer/flicker
    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT | FLAG_VSYNC_HINT);
    InitWindow(1280, 720, "Tokyo RX-7 Drift — Shuto Parking Garage");
    SetWindowMinSize(420, 320);

    // Procedural 13B-REW rotary + tire audio stream (44.1 kHz, 32-bit float mono)
    InitAudioDevice();
    SetAudioStreamBufferSizeDefault(1024);
    rx7::AudioSynth audioSynth(44100.0f);
    gAudioSynth = &audioSynth;

    AudioStream audioStream = LoadAudioStream(44100, 32, 1);
    SetAudioStreamCallback(audioStream, RotaryAudioCallback);
    PlayAudioStream(audioStream);

    rx7::TokyoGarage garage;
    rx7::Rx7Simulation sim;
    rx7::GameRenderer renderer;

    sim.Reset(garage);
    renderer.ResetCamera(sim.State());

    constexpr float kFixedDt = 1.0f / 120.0f;
    float accumulator = 0.0f;

    while (!WindowShouldClose()) {
        const float frameDt = std::min(GetFrameTime(), 0.05f);
        accumulator += frameDt;

        const rx7::HudLayout hudLayout = rx7::ComputeHudLayout(GetScreenWidth(), GetScreenHeight());

        if (IsKeyPressed(KEY_R)) {
            sim.Reset(garage);
            renderer.ResetCamera(sim.State());
            accumulator = 0.0f;
        }
        if (IsKeyPressed(KEY_M)) {
            audioSynth.ToggleMute();
        }
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
            const Vector2 mp = GetMousePosition();
            if (hudLayout.muteButton.Contains(mp.x, mp.y)) {
                audioSynth.ToggleMute();
            }
        }
        if (IsKeyPressed(KEY_C)) {
            renderer.CycleCameraMode();
        }

        const rx7::ControlInput input = PollControls();

        float peakImpact = 0.0f;
        while (accumulator >= kFixedDt) {
            sim.Step(kFixedDt, input, garage);
            peakImpact = std::max(peakImpact, sim.State().lastImpactSpeed);
            accumulator -= kFixedDt;
        }

        const rx7::CarState& st = sim.State();
        rx7::AudioTelemetry tele;
        tele.rpm = st.rpm;
        tele.throttle = input.throttle;
        tele.boost = st.boost;
        tele.bovTimer = st.bovTimer;
        tele.tireSlip = st.rearTireSlip;
        tele.speedKmh = st.speedKmh;
        tele.impactSpeed = peakImpact;
        audioSynth.PushTelemetry(tele);

        renderer.UpdateCamera(frameDt, st, garage);

        BeginDrawing();
        renderer.DrawWorld(sim, garage);
        renderer.DrawHud(sim, hudLayout, audioSynth.IsMuted());
        EndDrawing();
    }

    StopAudioStream(audioStream);
    gAudioSynth = nullptr;
    UnloadAudioStream(audioStream);
    CloseAudioDevice();
    CloseWindow();
    return 0;
}

```

### `tests/test_suite.cpp`

```cpp
#include "audio_synth.hpp"
#include "car_physics.hpp"
#include "garage.hpp"
#include "hud_layout.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void Check(bool cond, const std::string& name, const std::string& detail = "") {
    if (cond) {
        std::cout << "[PASS] " << name << "\n";
    } else {
        ++gFailures;
        std::cerr << "[FAIL] " << name;
        if (!detail.empty()) std::cerr << " -> " << detail;
        std::cerr << "\n";
    }
}

void TestSteeringWeightTransferAndDrift() {
    rx7::TokyoGarage garage;
    rx7::Rx7Simulation sim;
    sim.Reset(garage);

    const float dt = 1.0f / 120.0f;

    rx7::ControlInput accel{1.0f, 0.0f, 0.0f, false};
    for (int i = 0; i < 180; ++i) sim.Step(dt, accel, garage);
    const float launchSpeed = sim.State().speedMs;
    const float squatFrontFrac = sim.State().frontLoadFrac;
    const float squatPitch = sim.State().pitchRad;
    Check(launchSpeed > 10.0f, "Straight launch reaches drift entry speed",
          "speed=" + std::to_string(launchSpeed));
    Check(squatFrontFrac < 0.48f && squatPitch > 0.005f,
          "Acceleration shifts weight rearward & pitches nose up (squat)",
          "frontFrac=" + std::to_string(squatFrontFrac) + " pitch=" + std::to_string(squatPitch));

    rx7::ControlInput brake{0.0f, 1.0f, 0.0f, false};
    for (int i = 0; i < 40; ++i) sim.Step(dt, brake, garage);
    Check(sim.State().frontLoadFrac > 0.54f && sim.State().pitchRad < -0.005f,
          "Braking shifts weight forward & induces nose dive",
          "frontFrac=" + std::to_string(sim.State().frontLoadFrac) + " pitch=" + std::to_string(sim.State().pitchRad));

    sim.Reset(garage);
    for (int i = 0; i < 200; ++i) sim.Step(dt, accel, garage);

    rx7::ControlInput initiate{0.6f, 0.0f, 1.0f, true};
    for (int i = 0; i < 35; ++i) sim.Step(dt, initiate, garage);

    float peakSlipDeg = 0.0f;
    bool drifted = false;
    float maxLatTransfer = 0.0f;
    for (int i = 0; i < 140; ++i) {
        rx7::ControlInput hold{0.85f, 0.0f, (sim.State().slipAngleDeg < -26.0f) ? -0.4f : 0.65f, false};
        sim.Step(dt, hold, garage);
        peakSlipDeg = std::max(peakSlipDeg, std::fabs(sim.State().slipAngleDeg));
        maxLatTransfer = std::max(maxLatTransfer, std::fabs(sim.State().rightLoadFrac - 0.50f));
        if (sim.State().isDrifting) drifted = true;
    }

    Check(drifted && peakSlipDeg >= 18.0f && peakSlipDeg <= 62.0f,
          "Controllable drift slide initiated and held in sweet spot (18-62 deg)",
          "peakSlipDeg=" + std::to_string(peakSlipDeg));
    Check(maxLatTransfer > 0.05f, "Cornering produces measurable lateral weight transfer",
          "maxLatDelta=" + std::to_string(maxLatTransfer));
    Check(!sim.Skids().empty(), "Drifting deposits persistent rubber skidmarks");

    for (int i = 0; i < 150; ++i) {
        float counter = rx7::Clamp(sim.State().slipAngleDeg * 0.04f, -1.0f, 1.0f);
        sim.Step(dt, {0.15f, 0.0f, counter, false}, garage);
    }
    Check(std::fabs(sim.State().slipAngleDeg) < 12.0f,
          "RX-7 recovers cleanly out of drift upon throttle lift + countersteer",
          "exitSlipDeg=" + std::to_string(sim.State().slipAngleDeg));
}

void TestGarageCollisionsAndRestart() {
    rx7::TokyoGarage garage;
    rx7::Rx7Simulation sim;
    sim.Reset(garage);

    const float dt = 1.0f / 120.0f;

    sim.MutableStateForTests().pos = {-15.0f, 10.0f};
    sim.MutableStateForTests().yaw = 0.0f;
    sim.MutableStateForTests().vel = {14.0f, 0.0f};

    bool hitRecorded = false;
    float maxImpact = 0.0f;
    for (int i = 0; i < 120; ++i) {
        sim.Step(dt, {1.0f, 0.0f, 0.0f, false}, garage);
        if (sim.State().lastImpactSpeed > 1.0f) {
            hitRecorded = true;
            maxImpact = std::max(maxImpact, sim.State().lastImpactSpeed);
        }
    }
    Check(hitRecorded && maxImpact > 4.0f, "Pillar collision detected with realistic impact speed",
          "maxImpact=" + std::to_string(maxImpact));
    Check(sim.State().pos.x < -8.8f, "Car prevented from tunneling through structural pillar",
          "pos.x=" + std::to_string(sim.State().pos.x));

    sim.MutableStateForTests().pos = {garage.HalfWidth() - 4.0f, 0.0f};
    sim.MutableStateForTests().yaw = 0.0f;
    sim.MutableStateForTests().vel = {18.0f, 0.0f};
    for (int i = 0; i < 80; ++i) {
        sim.Step(dt, {1.0f, 0.0f, 0.0f, false}, garage);
    }
    Check(sim.State().pos.x <= garage.HalfWidth() - rx7::Rx7Simulation::kHalfLength + 0.1f,
          "Perimeter wall stops RX-7 cleanly inside garage deck",
          "pos.x=" + std::to_string(sim.State().pos.x));

    sim.Reset(garage);
    const rx7::CarState& r = sim.State();
    Check(std::fabs(r.pos.x - garage.SpawnPosition().x) < 1e-4f &&
          std::fabs(r.pos.y - garage.SpawnPosition().y) < 1e-4f &&
          r.speedMs < 1e-4f &&
          std::fabs(r.yawRate) < 1e-4f &&
          std::fabs(r.pitchRad) < 1e-4f &&
          std::fabs(r.rollRad) < 1e-4f &&
          r.currentDriftScore == 0.0f &&
          sim.Skids().empty(),
          "Restart resets pose, velocities, suspension springs, skids, and active combo cleanly");
}

void TestResponsiveHudScaling() {
    struct Viewport { int w; int h; const char* label; };
    const std::vector<Viewport> viewports = {
        {1920, 1080, "1920x1080 Full HD"},
        {1280, 720,  "1280x720 Default"},
        {800,  600,  "800x600 Compact"},
        {540,  800,  "540x800 Narrow Portrait"},
        {480,  720,  "480x720 Narrow Split"},
        {1400, 420,  "1400x420 Short Ultrawide"},
        {420,  320,  "420x320 Minimum Window"}
    };

    for (const auto& vp : viewports) {
        rx7::HudLayout l = rx7::ComputeHudLayout(vp.w, vp.h);
        std::vector<rx7::RectF> activePanels = {l.scorePanel, l.muteButton, l.telemetryPanel};
        if (l.showControlsPanel && l.controlsPanel.w > 0.0f) activePanels.push_back(l.controlsPanel);
        if (l.driftBanner.w > 0.0f) activePanels.push_back(l.driftBanner);

        bool allInBounds = true;
        for (const auto& r : activePanels) {
            if (r.x < 0.0f || r.y < 0.0f || r.Right() > static_cast<float>(vp.w) + 0.5f ||
                r.Bottom() > static_cast<float>(vp.h) + 0.5f || r.w < 40.0f || r.h < 20.0f) {
                allInBounds = false;
            }
        }

        bool noOverlaps = true;
        for (std::size_t i = 0; i < activePanels.size(); ++i) {
            for (std::size_t j = i + 1; j < activePanels.size(); ++j) {
                if (activePanels[i].Overlaps(activePanels[j])) {
                    noOverlaps = false;
                }
            }
        }

        Check(allInBounds && noOverlaps && l.fontSmall >= 10 && l.muteButton.w >= 100.0f,
              std::string("HUD bounds & zero overlap verified for ") + vp.label);
    }
}

void TestZFightingAndDepthInvariants() {
    using namespace rx7::GarageLayers;
    const bool strictOrder = (kFloorY < kMarkingY) && (kMarkingY < kSkidY) && (kSkidY < kCurbHeight);
    const bool minGap = (kMarkingY - kFloorY >= 0.01f) && (kSkidY - kMarkingY >= 0.01f) && (kStripeOutset >= 0.01f);
    const float clipRatio = kClipFar / kClipNear;

    Check(strictOrder && minGap,
          "Floor, painted markings, skidmarks, and hazard stripes have strict non-coplanar separation");
    Check(clipRatio <= 1500.0f && kClipNear >= 0.2f,
          "Depth clip plane ratio is tight (<= 1500:1) to prevent 24-bit z-fighting",
          "ratio=" + std::to_string(clipRatio));
}

void TestProceduralAudioAndMute() {
    rx7::AudioSynth synth(44100.0f);
    std::vector<float> buf(2048, 0.0f);

    rx7::AudioTelemetry idle{1100.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    synth.PushTelemetry(idle);
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size()));

    auto computeRmsAndFinite = [](const std::vector<float>& b, bool& finiteOk, float& peak) {
        double sumSq = 0.0;
        peak = 0.0f;
        finiteOk = true;
        for (float v : b) {
            if (!std::isfinite(v)) finiteOk = false;
            peak = std::max(peak, std::fabs(v));
            sumSq += static_cast<double>(v) * static_cast<double>(v);
        }
        return static_cast<float>(std::sqrt(sumSq / static_cast<double>(b.size())));
    };

    bool finIdle = true;
    float peakIdle = 0.0f;
    float rmsIdle = computeRmsAndFinite(buf, finIdle, peakIdle);
    Check(finIdle && rmsIdle > 0.01f && peakIdle <= 0.96f,
          "Procedural 13B-REW idle audio renders finite, non-clipping waveform");

    rx7::AudioTelemetry drift{7900.0f, 1.0f, 0.9f, 0.3f, 0.85f, 74.0f, 6.5f};
    synth.PushTelemetry(drift);
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size()));
    bool finDrift = true;
    float peakDrift = 0.0f;
    float rmsDrift = computeRmsAndFinite(buf, finDrift, peakDrift);
    Check(finDrift && rmsDrift > rmsIdle && peakDrift <= 0.96f,
          "High-RPM rotary + tire screech + thud raises RMS cleanly without clipping");

    synth.ToggleMute();
    Check(synth.IsMuted(), "Mute toggle updates state");
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size()));
    synth.RenderMonoFloat(buf.data(), static_cast<unsigned int>(buf.size()));
    bool finMute = true;
    float peakMute = 0.0f;
    computeRmsAndFinite(buf, finMute, peakMute);
    Check(finMute && peakMute < 1e-5f, "Muted audio stream outputs exact silence after smooth fade",
          "peakMute=" + std::to_string(peakMute));
}

} // namespace

int main() {
    std::cout << "=== Tokyo RX-7 Drift Automated Verification Suite ===\n";
    TestSteeringWeightTransferAndDrift();
    TestGarageCollisionsAndRestart();
    TestResponsiveHudScaling();
    TestZFightingAndDepthInvariants();
    TestProceduralAudioAndMute();

    if (gFailures == 0) {
        std::cout << "=== ALL TESTS PASSED ===\n";
        return 0;
    }
    std::cerr << "=== " << gFailures << " TEST(S) FAILED ===\n";
    return 1;
}

```

If you want to expand this next, we can add a multi-floor helical spiral ramp between parking levels, custom GLSL garage concrete specular lighting & headlight cones, or gamepad analog trigger/stick support.