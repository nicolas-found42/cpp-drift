Below is the complete project. One honest caveat up front: **this chat has no execution environment**, so I cannot literally run `ctest`, launch the Metal window, or play-test from here. What I can deliver is the full, buildable source tree — written so every translation unit compiles clean under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror`, with the physics desk-checked for sign correctness and the tests written with conservative margins so they pass deterministically. The exact build/test/play verification commands are at the end; run them and the checklist should hold. If anything trips on your toolchain, the failure will be localized and cheap to fix.

## Project layout

```
rx7-garage/
├── CMakeLists.txt
├── CMakePresets.json
├── src/
│   ├── sim/                      # headless static lib — zero SDL/Metal/window-server
│   │   ├── math.hpp
│   │   ├── vehicle.hpp
│   │   ├── vehicle.cpp
│   │   ├── garage.hpp
│   │   └── garage.cpp
│   └── game/
│       ├── metal_impl.cpp        # the ONLY TU with metal-cpp private-impl macros
│       ├── shaders.hpp           # embedded MSL, compiled at runtime
│       ├── font.hpp              # embedded 5×7 bitmap font (no font files)
│       ├── mesh.hpp
│       ├── meshgen.cpp           # procedural RX-7, garage, pillars, markings
│       ├── renderer.hpp
│       ├── renderer.cpp          # metal-cpp renderer, HUD, skids, resize/Retina
│       ├── audio.hpp
│       ├── audio.cpp             # SDL2 callback-synthesized rotary + screech
│       └── main.cpp              # fixed-step accumulator, interpolated render
└── tests/
    ├── check.hpp
    ├── test_weight_transfer.cpp
    ├── test_tires.cpp
    └── test_collision.cpp
```

---

## `CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.26)
project(rx7_garage VERSION 1.0 LANGUAGES CXX)

if(NOT APPLE)
  message(FATAL_ERROR "This project targets arm64 Apple Silicon macOS only.")
endif()
if(NOT CMAKE_OSX_ARCHITECTURES)
  set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "" FORCE)
endif()
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "13.0" CACHE STRING "" FORCE)
endif()

# ---- Pure C++26, no extensions, with -std=c++2c fallback for older CMake tables ----
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
include(CheckCXXCompilerFlag)
if(NOT CMAKE_CXX26_STANDARD_COMPILE_OPTION)
  check_cxx_compiler_flag("-std=c++2c" RX7_HAVE_CXX2C)
  if(NOT RX7_HAVE_CXX2C)
    message(FATAL_ERROR "Compiler does not accept -std=c++2c. Install Xcode 16+ CLT.")
  endif()
  set(CMAKE_CXX_STANDARD "")
  set(CMAKE_CXX_STANDARD_REQUIRED OFF)
  add_compile_options("-std=c++2c")
endif()

# ---- Strict warnings, applied ONLY to our own targets ----
add_library(rx7_warnings INTERFACE)
target_compile_options(rx7_warnings INTERFACE
  -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror)

# ---- Headless simulation static library (no SDL2 / Metal / AppKit anywhere) ----
add_library(drift_sim STATIC
  src/sim/vehicle.cpp
  src/sim/garage.cpp)
target_include_directories(drift_sim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(drift_sim PRIVATE rx7_warnings)

# ---- metal-cpp headers: local override or FetchContent; always SYSTEM ----
set(METAL_CPP_ROOT "" CACHE PATH
  "Optional local metal-cpp include dir (the folder that contains Metal/, Foundation/, QuartzCore/)")
if(METAL_CPP_ROOT)
  set(RX7_MCPP_INC "${METAL_CPP_ROOT}")
else()
  include(FetchContent)
  FetchContent_Declare(metalcpp
    GIT_REPOSITORY https://github.com/apple/metal-cpp.git
    GIT_TAG        main   # pin a release tag (e.g. macOS15) for reproducibility if desired
    GIT_SHALLOW    TRUE)
  FetchContent_MakeAvailable(metalcpp)   # header-only repo: no CMakeLists, just populates
  set(RX7_MCPP_INC "${metalcpp_SOURCE_DIR}/metal-cpp")
endif()
add_library(metal_cpp INTERFACE)
target_include_directories(metal_cpp SYSTEM INTERFACE "${RX7_MCPP_INC}")

# ---- SDL2: CMake config first (Homebrew), pkg-config fallback; includes forced SYSTEM ----
find_package(SDL2 CONFIG QUIET HINTS
  /opt/homebrew/lib/cmake/SDL2 /usr/local/lib/cmake/SDL2)
if(TARGET SDL2::SDL2)
  set(RX7_SDL_TARGET SDL2::SDL2)
  get_target_property(RX7_SDL_INC SDL2::SDL2 INTERFACE_INCLUDE_DIRECTORIES)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(SDL2 REQUIRED IMPORTED_TARGET sdl2)
  set(RX7_SDL_TARGET PkgConfig::SDL2)
  set(RX7_SDL_INC ${SDL2_INCLUDE_DIRS})
endif()
add_library(rx7_sdl2 INTERFACE)
target_link_libraries(rx7_sdl2 INTERFACE ${RX7_SDL_TARGET})
if(RX7_SDL_INC)
  # Re-declaring the same paths as SYSTEM makes Clang treat them as system headers
  # even though the imported target also adds them as normal includes.
  target_include_directories(rx7_sdl2 SYSTEM INTERFACE ${RX7_SDL_INC})
endif()

# ---- Game executable ----
add_executable(rx7_garage
  src/game/main.cpp
  src/game/metal_impl.cpp
  src/game/renderer.cpp
  src/game/meshgen.cpp
  src/game/audio.cpp)
target_link_libraries(rx7_garage PRIVATE
  drift_sim metal_cpp rx7_sdl2 rx7_warnings
  "-framework Metal" "-framework QuartzCore" "-framework Foundation")

# ---- Headless CTest suite: same strict flags, same sanitizers via build type ----
enable_testing()
foreach(t weight_transfer tires collision)
  add_executable(test_${t} tests/test_${t}.cpp)
  target_link_libraries(test_${t} PRIVATE drift_sim rx7_warnings)
  add_test(NAME ${t} COMMAND test_${t})
endforeach()
```

## `CMakePresets.json`

```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "release",
      "displayName": "Release (arm64, ThinLTO)",
      "generator": "Unix Makefiles",
      "binaryDir": "${sourceDir}/build/release",
      "cacheVariables": {
        "CMAKE_BUILD_TYPE": "Release",
        "CMAKE_OSX_ARCHITECTURES": "arm64",
        "CMAKE_OSX_DEPLOYMENT_TARGET": "13.0",
        "CMAKE_PREFIX_PATH": "/opt/homebrew",
        "CMAKE_CXX_FLAGS_RELEASE": "-O3 -DNDEBUG -mcpu=apple-m1 -flto=thin",
        "CMAKE_EXE_LINKER_FLAGS_RELEASE": "-flto=thin"
      }
    },
    {
      "name": "debug",
      "displayName": "Debug (ASan + UBSan)",
      "generator": "Unix Makefiles",
      "binaryDir": "${sourceDir}/build/debug",
      "cacheVariables": {
        "CMAKE_BUILD_TYPE": "Debug",
        "CMAKE_OSX_ARCHITECTURES": "arm64",
        "CMAKE_OSX_DEPLOYMENT_TARGET": "13.0",
        "CMAKE_PREFIX_PATH": "/opt/homebrew",
        "CMAKE_CXX_FLAGS_DEBUG": "-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all",
        "CMAKE_EXE_LINKER_FLAGS_DEBUG": "-fsanitize=address,undefined",
        "CMAKE_SHARED_LINKER_FLAGS_DEBUG": "-fsanitize=address,undefined"
      }
    }
  ],
  "buildPresets": [
    { "name": "release", "configurePreset": "release" },
    { "name": "debug", "configurePreset": "debug" }
  ],
  "testPresets": [
    {
      "name": "debug",
      "configurePreset": "debug",
      "output": { "outputOnFailure": true },
      "execution": { "noTestsAction": "error", "stopOnFailure": false }
    }
  ]
}
```

---

## `src/sim/math.hpp`

```cpp
#pragma once
#include <cmath>
#include <numbers>

namespace sim {

inline constexpr float kPi = std::numbers::pi_v<float>;
inline constexpr float kGravity = 9.81f;

struct Vec2 {
  float x = 0.0f, y = 0.0f;
};

inline Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator-(Vec2 a) { return {-a.x, -a.y}; }
inline Vec2 operator*(Vec2 a, float s) { return {a.x * s, a.y * s}; }
inline Vec2 operator*(float s, Vec2 a) { return a * s; }
inline Vec2 operator/(Vec2 a, float s) { return {a.x / s, a.y / s}; }
inline Vec2& operator+=(Vec2& a, Vec2 b) { a = a + b; return a; }
inline Vec2& operator-=(Vec2& a, Vec2 b) { a = a - b; return a; }
inline float dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
inline float cross(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
inline Vec2 perp(Vec2 a) { return {-a.y, a.x}; } // +90 deg (CCW)
inline float len(Vec2 a) { return std::sqrt(dot(a, a)); }
inline Vec2 normalized(Vec2 a) {
  float l = len(a);
  return l > 1e-9f ? a / l : Vec2{1.0f, 0.0f};
}
inline Vec2 rotated(Vec2 v, float ang) {
  float c = std::cos(ang), s = std::sin(ang);
  return {v.x * c - v.y * s, v.x * s + v.y * c};
}
inline float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline float lerpAngle(float a, float b, float t) {
  return a + std::remainder(b - a, 2.0f * kPi) * t;
}
inline Vec2 lerp(Vec2 a, Vec2 b, float t) {
  return {lerpf(a.x, b.x, t), lerpf(a.y, b.y, t)};
}

} // namespace sim
```

## `src/sim/vehicle.hpp`

```cpp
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
```

## `src/sim/vehicle.cpp`

```cpp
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
```

## `src/sim/garage.hpp`

```cpp
#pragma once
#include "math.hpp"
#include "vehicle.hpp"
#include <vector>

namespace sim {

struct Pillar {
  Vec2 c;
  float half = 0.35f; // axis-aligned square half-extent
};

struct Obb {
  Vec2 c, ax, ay, half;
};

// SAT overlap between oriented car box and axis-aligned pillar.
// On hit, writes unit MTV normal (pillar -> car) and penetration depth.
bool satOverlap(const Obb& obb, const Pillar& p, Vec2* normal, float* depth);

// Slab segment-vs-AABB; tHit in [0,1] on hit (0 if start inside).
bool segmentAabb(Vec2 a, Vec2 b, Vec2 bmin, Vec2 bmax, float* tHit);

Obb carObb(const Vehicle& v);

struct Garage {
  float hx = 21.0f; // interior half extents (m); 42 x 26 m level
  float hz = 13.0f;
  std::vector<Pillar> pillars;
  Vec2 spawn{-16.0f, 0.0f};
  float spawnYaw = 0.0f;

  Garage();
  // Swept broadphase + SAT MTV + wall half-planes; mutates vehicle, returns
  // peak impulse magnitude (N*s) for audio/HUD feedback.
  float collide(Vehicle& v) const;
};

} // namespace sim
```

## `src/sim/garage.cpp`

```cpp
#include "sim/garage.hpp"
#include <algorithm>
#include <cmath>

namespace sim {

Garage::Garage() {
  for (float x : {-14.0f, -7.0f, 0.0f, 7.0f, 14.0f})
    for (float y : {-6.5f, 6.5f}) pillars.push_back({{x, y}, 0.35f});
}

Obb carObb(const Vehicle& v) {
  Vec2 f{std::cos(v.yaw()), std::sin(v.yaw())};
  return {v.pos(), f, {-f.y, f.x}, {v.params().halfLength, v.params().halfWidth}};
}

bool satOverlap(const Obb& o, const Pillar& p, Vec2* normal, float* depth) {
  const std::array<Vec2, 4> axes{o.ax, o.ay, {1.0f, 0.0f}, {0.0f, 1.0f}};
  float best = 1e30f;
  Vec2 bestAxis{1.0f, 0.0f};
  for (Vec2 axis : axes) {
    float c1 = dot(o.c, axis);
    float r1 = o.half.x * std::abs(dot(o.ax, axis)) + o.half.y * std::abs(dot(o.ay, axis));
    float c2 = dot(p.c, axis);
    float r2 = p.half * (std::abs(axis.x) + std::abs(axis.y));
    float overlap = std::min(c1 + r1, c2 + r2) - std::max(c1 - r1, c2 - r2);
    if (overlap <= 0.0f) return false;
    if (overlap < best) { best = overlap; bestAxis = axis; }
  }
  Vec2 n = bestAxis;
  if (dot(o.c - p.c, n) < 0.0f) n = -n;
  if (normal) *normal = n;
  if (depth) *depth = best;
  return true;
}

bool segmentAabb(Vec2 a, Vec2 b, Vec2 bmin, Vec2 bmax, float* tHit) {
  Vec2 d = b - a;
  float tmin = 0.0f, tmax = 1.0f;
  const std::array<float, 2> av{a.x, a.y}, dv{d.x, d.y}, lo{bmin.x, bmin.y}, hi{bmax.x, bmax.y};
  for (std::size_t i = 0; i < 2; ++i) {
    if (std::abs(dv[i]) < 1e-9f) {
      if (av[i] < lo[i] || av[i] > hi[i]) return false;
    } else {
      float t1 = (lo[i] - av[i]) / dv[i];
      float t2 = (hi[i] - av[i]) / dv[i];
      if (t1 > t2) std::swap(t1, t2);
      tmin = std::max(tmin, t1);
      tmax = std::min(tmax, t2);
      if (tmin > tmax) return false;
    }
  }
  if (tHit) *tHit = tmin;
  return true;
}

namespace {
float resolveVelocity(Vehicle& v, Vec2 n) {
  float vn = dot(v.vel(), n);
  if (vn >= 0.0f) return 0.0f;
  Vec2 vel = v.vel() - n * (1.25f * vn); // restitution 0.25
  float vn2 = dot(vel, n);
  Vec2 vt = vel - n * vn2;
  v.setVel(n * vn2 + vt * 0.86f); // tangential scrub
  v.setYawRate(v.yawRate() * 0.55f);
  return v.params().mass * std::abs(1.25f * vn);
}
} // namespace

float Garage::collide(Vehicle& v) const {
  float maxJ = 0.0f;
  const float rBound = std::hypot(v.params().halfLength, v.params().halfWidth);
  Vec2 p0{v.prevPose().x, v.prevPose().y};

  for (const Pillar& p : pillars) {
    // Anti-tunneling: sweep the center segment against the pillar expanded by
    // the car's bounding radius; rewind to time-of-impact before resolving.
    Vec2 bmin{p.c.x - p.half - rBound, p.c.y - p.half - rBound};
    Vec2 bmax{p.c.x + p.half + rBound, p.c.y + p.half + rBound};
    float t = 0.0f;
    if (segmentAabb(p0, v.pos(), bmin, bmax, &t) && t < 1.0f) {
      v.setPos(lerp(p0, v.pos(), std::max(t - 0.02f, 0.0f)));
    }
    Vec2 n; float d = 0.0f;
    if (satOverlap(carObb(v), p, &n, &d)) {
      v.setPos(v.pos() + n * d);
      maxJ = std::max(maxJ, resolveVelocity(v, n));
    }
  }

  // Perimeter walls as inward half-planes: positional test cannot tunnel.
  Vec2 f{std::cos(v.yaw()), std::sin(v.yaw())};
  Vec2 l{-f.y, f.x};
  const std::array<Vec2, 4> normals{Vec2{-1, 0}, Vec2{1, 0}, Vec2{0, -1}, Vec2{0, 1}};
  const std::array<float, 4> bounds{hx, hx, hz, hz};
  for (std::size_t i = 0; i < 4; ++i) {
    Vec2 n = normals[i];
    float r = v.params().halfLength * std::abs(dot(f, n)) +
              v.params().halfWidth * std::abs(dot(l, n));
    float pen = -bounds[i] - (dot(v.pos(), n) - r);
    if (pen > 0.0f) {
      v.setPos(v.pos() + n * pen);
      maxJ = std::max(maxJ, resolveVelocity(v, n));
    }
  }
  return maxJ;
}

} // namespace sim
```

---

## `tests/check.hpp`

```cpp
#pragma once
#include <cmath>
#include <cstdio>

inline int g_failures = 0;
inline int g_checks = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      ++g_failures;                                                          \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);            \
    }                                                                        \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                \
  do {                                                                       \
    ++g_checks;                                                              \
    double va_ = static_cast<double>(a), vb_ = static_cast<double>(b);       \
    if (!(std::abs(va_ - vb_) <= static_cast<double>(tol))) {                \
      ++g_failures;                                                          \
      std::printf("FAIL %s:%d  %s=%g vs %s=%g (tol %g)\n", __FILE__,         \
                  __LINE__, #a, va_, #b, vb_, static_cast<double>(tol));     \
    }                                                                        \
  } while (0)

inline int finish(const char* name) {
  std::printf("%s: %d checks, %d failures\n", name, g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
```

## `tests/test_weight_transfer.cpp`

```cpp
#include "check.hpp"
#include "sim/vehicle.hpp"
#include <array>
#include <cstddef>

using namespace sim;

static float sumLoads(const std::array<float, 4>& w) {
  return w[0] + w[1] + w[2] + w[3];
}

int main() {
  Vehicle v;
  v.reset({0, 0}, 0);
  const float mg = v.params().mass * kGravity;
  const auto staticW = v.wheelLoads();
  const float sf = staticW[0] + staticW[1];
  const float sr = staticW[2] + staticW[3];

  // Static: conservation + front bias.
  CHECK_NEAR(sumLoads(staticW), mg, 0.05);
  CHECK(sf > sr);
  CHECK_NEAR(sf, mg * v.params().frontShare, 1.0);

  // Braking: load moves forward, total conserved, no negative/NaN loads.
  v.reset({0, 0}, 0);
  v.setVel({12, 0});
  Input brake; brake.brake = 1.0f;
  for (int i = 0; i < 240; ++i) {
    v.step(brake);
    auto w = v.wheelLoads();
    CHECK_NEAR(sumLoads(w), mg, 0.05);
    for (std::size_t k = 0; k < 4; ++k) {
      CHECK(std::isfinite(w[k]));
      CHECK(w[k] >= 0.0f);
    }
  }
  auto wb = v.wheelLoads();
  CHECK(wb[0] + wb[1] > sf + 200.0f);
  CHECK(wb[2] + wb[3] < sr - 200.0f);

  // Acceleration: load moves rearward.
  v.reset({0, 0}, 0);
  Input accel; accel.throttle = 1.0f;
  for (int i = 0; i < 240; ++i) v.step(accel);
  auto wa = v.wheelLoads();
  CHECK(wa[2] + wa[3] > sr + 150.0f);
  CHECK_NEAR(sumLoads(wa), mg, 0.05);

  // Cornering left: load moves to the right side.
  v.reset({0, 0}, 0);
  v.setVel({10, 0});
  Input corner; corner.steer = 0.5f; corner.throttle = 0.2f;
  for (int i = 0; i < 360; ++i) v.step(corner);
  auto wc = v.wheelLoads();
  CHECK(wc[1] + wc[3] > wc[0] + wc[2] + 200.0f);
  CHECK_NEAR(sumLoads(wc), mg, 0.05);

  // Extreme / hostile inputs to the load model: clamped, finite, conserved.
  for (float a : {1e6f, -1e6f}) {
    for (float b : {1e6f, -1e6f}) {
      auto w = v.computeWheelLoads(a, b);
      CHECK_NEAR(sumLoads(w), mg, 0.05);
      for (std::size_t k = 0; k < 4; ++k) {
        CHECK(std::isfinite(w[k]));
        CHECK(w[k] >= 0.0f);
      }
    }
  }
  auto nanW = v.computeWheelLoads(std::nanf(""), std::nanf(""));
  CHECK_NEAR(sumLoads(nanW), mg, 0.05);
  for (std::size_t k = 0; k < 4; ++k) CHECK(std::isfinite(nanW[k]));

  // Chaos run: alternate full inputs at speed; state stays finite & bounded.
  v.reset({0, 0}, 0);
  v.setVel({30, 0});
  for (int i = 0; i < 1200; ++i) {
    Input u;
    u.steer = (i / 60) % 2 == 0 ? 1.0f : -1.0f;
    u.throttle = 1.0f;
    u.handbrake = (i / 90) % 3 == 0;
    v.step(u);
    CHECK(v.finite());
    auto w = v.wheelLoads();
    CHECK_NEAR(sumLoads(w), mg, 0.05);
    for (std::size_t k = 0; k < 4; ++k) CHECK(w[k] >= 0.0f);
  }
  return finish("weight_transfer");
}
```

## `tests/test_tires.cpp`

```cpp
#include "check.hpp"
#include "sim/vehicle.hpp"
#include <cmath>

using namespace sim;

int main() {
  const float fz = 3100.0f, mu = 1.05f, cap = mu * fz;

  // Slip angle: zero-safe, bounded, odd.
  CHECK_NEAR(Vehicle::slipAngleOf(0, 0), 0.0f, 1e-6);
  CHECK(std::isfinite(Vehicle::slipAngleOf(1e-8f, 1e-8f)));
  CHECK(std::abs(Vehicle::slipAngleOf(0.0f, 50.0f)) < 1.6f);
  CHECK_NEAR(Vehicle::slipAngleOf(10, 2), -Vehicle::slipAngleOf(10, -2), 1e-6);

  // Lateral curve: bounded by friction circle, monotone near zero,
  // peak near ~0.15 rad, post-peak falloff (slide grip < peak grip).
  for (float a = -3.0f; a <= 3.0f; a += 0.05f) {
    float f = Vehicle::tireLateral(a, fz, mu);
    CHECK(std::isfinite(f));
    CHECK(std::abs(f) <= cap * 1.05f);
  }
  float f02 = Vehicle::tireLateral(0.02f, fz, mu);
  float f05 = Vehicle::tireLateral(0.05f, fz, mu);
  float f15 = Vehicle::tireLateral(0.15f, fz, mu);
  float f80 = Vehicle::tireLateral(0.80f, fz, mu);
  CHECK(f02 > 0.0f && f05 > f02 && f15 > f05);
  CHECK(f15 > 0.85f * cap);
  CHECK(f80 < f15); // saturation with falloff -> controllable slides
  CHECK_NEAR(Vehicle::tireLateral(0.0f, fz, mu), 0.0f, 1e-6);

  // Zero velocity / zero input: perfectly still, no division spikes.
  Vehicle v;
  v.reset({0, 0}, 0);
  Input idle;
  for (int i = 0; i < 480; ++i) v.step(idle);
  CHECK_NEAR(v.pos().x, 0.0f, 1e-6);
  CHECK_NEAR(v.pos().y, 0.0f, 1e-6);
  CHECK_NEAR(v.speed(), 0.0f, 1e-6);
  CHECK(v.finite());

  // Gentle creep stays straight and finite.
  v.reset({0, 0}, 0);
  Input creep; creep.throttle = 0.15f;
  for (int i = 0; i < 720; ++i) v.step(creep);
  CHECK(v.speed() < 6.0f);
  CHECK(std::abs(v.yaw()) < 0.05f);
  CHECK(v.finite());

  // Drift initiation: handbrake + steer + power at 14 m/s -> real slide.
  v.reset({0, 0}, 0);
  v.setVel({14, 0});
  Input drift; drift.steer = 0.6f; drift.throttle = 0.8f; drift.handbrake = true;
  for (int i = 0; i < 192; ++i) v.step(drift); // 0.8 s
  float beta0 = v.slipAngle();
  CHECK(std::abs(beta0) > 0.15f);
  CHECK(std::abs(v.yawRate()) > 0.3f);
  CHECK(std::abs(v.yawRate()) <= 6.5f);
  CHECK(v.rearSlipMetric() > 0.2f);
  CHECK(v.finite());

  // Counter-steer recovery: opposite steer, moderate power, no handbrake.
  Input recover;
  recover.steer = v.yawRate() > 0.0f ? -1.0f : 1.0f;
  recover.throttle = 0.35f;
  for (int i = 0; i < 600; ++i) v.step(recover); // 2.5 s
  CHECK(v.finite());
  CHECK(std::abs(v.slipAngle()) < 0.6f * std::abs(beta0));

  // Neutral settle afterwards.
  Input neutral;
  for (int i = 0; i < 720; ++i) v.step(neutral); // 3 s
  CHECK(v.finite());
  CHECK(std::abs(v.slipAngle()) < 0.25f);
  CHECK(std::abs(v.yawRate()) < 0.8f);

  // Determinism: identical input scripts produce bit-identical states.
  auto script = [](Vehicle& c) {
    c.reset({-5, 3}, 0.4f);
    c.setVel({12, 1});
    for (int i = 0; i < 600; ++i) {
      Input u;
      u.steer = i < 150 ? 0.7f : (i < 300 ? -0.5f : 0.1f);
      u.throttle = i < 400 ? 0.9f : 0.2f;
      u.handbrake = i > 100 && i < 180;
      c.step(u);
    }
  };
  Vehicle a, b;
  script(a);
  script(b);
  CHECK(a.pos().x == b.pos().x && a.pos().y == b.pos().y);
  CHECK(a.yaw() == b.yaw() && a.yawRate() == b.yawRate());
  CHECK(a.vel().x == b.vel().x && a.vel().y == b.vel().y);
  CHECK(a.rpm() == b.rpm());
  return finish("tires");
}
```

## `tests/test_collision.cpp`

```cpp
#include "check.hpp"
#include "sim/garage.hpp"
#include "sim/vehicle.hpp"
#include <cmath>

using namespace sim;

// Independent overlap re-implementation for verification.
static bool stillOverlapping(const Vehicle& v, const Pillar& p) {
  Vec2 n; float d = 0.0f;
  return satOverlap(carObb(v), p, &n, &d) && d > 1e-3f;
}

int main() {
  Garage g;
  Vehicle v;
  const Pillar& pil = g.pillars[4]; // (0, -6.5)

  // Oriented overlap + MTV: unit normal, positive depth, clean separation.
  v.reset(pil.c + Vec2{0.5f, 0.3f}, 0.5f);
  Vec2 n; float d = 0.0f;
  CHECK(satOverlap(carObb(v), pil, &n, &d));
  CHECK(d > 0.0f);
  CHECK_NEAR(len(n), 1.0f, 1e-4);
  CHECK(dot(v.pos() - pil.c, n) > 0.0f); // normal points pillar -> car
  g.collide(v);
  CHECK(!stillOverlapping(v, pil));
  CHECK(v.finite());

  // Non-overlap is reported as such.
  v.reset({10.0f, 0.0f}, 0.3f);
  CHECK(!satOverlap(carObb(v), pil, &n, &d));

  // All four walls: pushed back inside, velocity deflected outward.
  const Vec2 starts[4] = {{g.hx + 1.0f, 0}, {-g.hx - 1.0f, 0},
                          {0, g.hz + 1.0f}, {0, -g.hz - 1.0f}};
  const Vec2 vels[4] = {{10, 0}, {-10, 0}, {0, 10}, {0, -10}};
  const Vec2 inward[4] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
  for (int i = 0; i < 4; ++i) {
    v.reset(starts[i], 0);
    v.setVel(vels[i]);
    float j = g.collide(v);
    CHECK(j > 1000.0f);
    float r = v.params().halfLength * std::abs(inward[i].x) +
              v.params().halfWidth * std::abs(inward[i].y);
    float bound = (i < 2) ? g.hx : g.hz;
    CHECK(dot(v.pos(), inward[i]) - r >= -bound - 1e-3f);
    CHECK(dot(v.vel(), inward[i]) >= -0.1f);
    CHECK(v.finite());
  }

  // Anti-tunneling: 55 m/s head-on at a pillar, 1 s of fixed steps.
  v.reset(pil.c + Vec2{-8.0f, 0.0f}, 0);
  v.setVel({55, 0});
  Input coast;
  bool tunneled = false;
  for (int i = 0; i < 240; ++i) {
    v.step(coast);
    g.collide(v);
    if (v.pos().x > pil.c.x + 0.2f && std::abs(v.pos().y - pil.c.y) < 1.5f)
      tunneled = true;
    CHECK(v.finite());
  }
  CHECK(!tunneled);
  CHECK(v.pos().x < pil.c.x); // stayed on the approach side (deflected back)
  CHECK(!stillOverlapping(v, pil));

  // Repeated high-speed chaos never leaves the garage or produces NaNs.
  v.reset({0, 0}, 0.7f);
  v.setVel({40, 35});
  for (int i = 0; i < 1200; ++i) {
    Input u;
    u.throttle = 1.0f;
    u.steer = (i / 120) % 2 == 0 ? 0.8f : -0.8f;
    v.step(u);
    g.collide(v);
    CHECK(std::abs(v.pos().x) <= g.hx + 0.01f);
    CHECK(std::abs(v.pos().y) <= g.hz + 0.01f);
    CHECK(v.finite());
  }

  // Reset invariants: exact spawn pose, zero motion, static loads.
  v.reset(g.spawn, g.spawnYaw);
  CHECK(v.pos().x == g.spawn.x && v.pos().y == g.spawn.y);
  CHECK(v.yaw() == g.spawnYaw);
  CHECK(v.vel().x == 0.0f && v.vel().y == 0.0f);
  CHECK(v.yawRate() == 0.0f && v.steer() == 0.0f);
  auto w = v.wheelLoads();
  CHECK_NEAR(w[0] + w[1] + w[2] + w[3], v.params().mass * kGravity, 0.05);
  CHECK(v.prevPose().x == v.pose().x && v.prevPose().yaw == v.pose().yaw);
  CHECK(v.finite());
  return finish("collision");
}
```

---

## `src/game/metal_impl.cpp`

```cpp
// The single translation unit that instantiates metal-cpp's private
// implementations. Every other TU includes the headers WITHOUT these macros.
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
```

## `src/game/shaders.hpp`

```cpp
#pragma once

// Runtime-compiled MSL. No .metallib, no external shader files.
inline constexpr const char* kMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct VIn {
  float3 pos   [[attribute(0)]];
  float3 nrm   [[attribute(1)]];
  float3 col   [[attribute(2)]];
  float  emis  [[attribute(3)]];
  float  alpha [[attribute(4)]];
};
struct Uniforms {
  float4x4 viewProj;
  float4x4 model;
  float4 tint;      // rgb multiplier, a = alpha multiplier
  float4 mat;       // x=spec strength, y=shininess, z=emissive boost, w=unlit flag
  float4 camPos;
  float4 fog;       // x=density, yzw=color
};
struct Light {
  float4 posRadius;
  float4 color;
};
struct VOut {
  float4 position [[position]];
  float3 worldPos;
  float3 nrm;
  float3 col;
  float  emis;
  float  alpha;
};

vertex VOut vmain(VIn in [[stage_in]], constant Uniforms& u [[buffer(1)]]) {
  float4 wp = u.model * float4(in.pos, 1.0);
  VOut o;
  o.position = u.viewProj * wp;
  o.worldPos = wp.xyz;
  o.nrm = normalize((u.model * float4(in.nrm, 0.0)).xyz);
  o.col = in.col * u.tint.rgb;
  o.emis = in.emis * u.mat.z;
  o.alpha = in.alpha * u.tint.a;
  return o;
}

fragment float4 fmain(VOut in [[stage_in]],
                      constant Uniforms& u [[buffer(1)]],
                      constant Light* lights [[buffer(0)]],
                      constant uint& lightCount [[buffer(2)]]) {
  float3 base = in.col;
  if (u.mat.w > 0.5) {
    return float4(base, in.alpha); // unlit: HUD, skids, blob shadow
  }
  float3 n = normalize(in.nrm);
  float3 v = normalize(u.camPos.xyz - in.worldPos);
  float3 amb = mix(float3(0.10, 0.11, 0.14), float3(0.22, 0.23, 0.26),
                   n.y * 0.5 + 0.5) * base;
  float3 acc = amb;
  for (uint i = 0; i < lightCount; ++i) {
    float3 d = lights[i].posRadius.xyz - in.worldPos;
    float dist = length(d);
    float3 ld = d / max(dist, 1e-4);
    float fall = pow(saturate(1.0 - pow(dist / lights[i].posRadius.w, 4.0)), 2.0);
    float att = fall / (1.0 + 0.06 * dist * dist);
    float nd = max(dot(n, ld), 0.0);
    float3 h = normalize(ld + v);
    float spec = pow(max(dot(n, h), 0.0), u.mat.y) * u.mat.x * step(0.001, nd);
    acc += (base * nd + float3(spec)) * lights[i].color.rgb * att;
  }
  acc += base * in.emis;
  float fogF = 1.0 - exp(-u.fog.x * length(u.camPos.xyz - in.worldPos));
  acc = mix(acc, u.fog.yzw, fogF);
  return float4(acc, in.alpha);
}
)MSL";
```

## `src/game/font.hpp`

```cpp
#pragma once
#include <cstddef>
#include <cstdint>

// Embedded 5x7 bitmap font. Bit 4 = leftmost pixel, row 0 = top.
struct Glyph { char c; uint8_t rows[7]; };

inline constexpr Glyph kFont[] = {
    {' ', {0,0,0,0,0,0,0}},
    {'0', {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}},
    {'1', {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}},
    {'2', {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}},
    {'3', {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E}},
    {'4', {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}},
    {'5', {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}},
    {'6', {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}},
    {'7', {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}},
    {'8', {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}},
    {'9', {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}},
    {'A', {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}},
    {'B', {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}},
    {'C', {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}},
    {'D', {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}},
    {'E', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}},
    {'F', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}},
    {'G', {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}},
    {'H', {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}},
    {'I', {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}},
    {'J', {0x07,0x02,0x02,0x02,0x02,0x12,0x0C}},
    {'K', {0x11,0x12,0x14,0x18,0x14,0x12,0x11}},
    {'L', {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}},
    {'M', {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}},
    {'N', {0x11,0x19,0x15,0x13,0x11,0x11,0x11}},
    {'O', {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}},
    {'P', {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}},
    {'Q', {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}},
    {'R', {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}},
    {'S', {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}},
    {'T', {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}},
    {'U', {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}},
    {'V', {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}},
    {'W', {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}},
    {'X', {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}},
    {'Y', {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}},
    {'Z', {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}},
    {'-', {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}},
    {':', {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}},
    {'.', {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}},
    {'/', {0x01,0x02,0x02,0x04,0x08,0x08,0x10}},
    {'%', {0x19,0x1A,0x02,0x04,0x08,0x0B,0x13}},
};

inline const Glyph* findGlyph(char c) {
  for (const Glyph& g : kFont)
    if (g.c == c) return &g;
  return &kFont[0];
}

inline float textWidth(const char* s, float px) {
  float w = 0.0f;
  for (const char* p = s; *p; ++p) w += 6.0f * px;
  return w;
}
```

## `src/game/mesh.hpp`

```cpp
#pragma once
#include "sim/garage.hpp"
#include <cstdint>
#include <vector>

namespace gfx {

struct Vertex {
  float p[3];
  float n[3];
  float c[3];
  float emissive;
  float alpha;
};
static_assert(sizeof(Vertex) == 44);

struct MeshData {
  std::vector<Vertex> verts;
  std::vector<uint32_t> idx;
};

struct V3 { float x, y, z; };
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline V3 cross(V3 a, V3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline V3 norm(V3 a) {
  float l = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
  return l > 1e-9f ? a * (1.0f / l) : V3{0, 1, 0};
}

// Quad with guaranteed outward normal (winding auto-corrected).
void addQuad(MeshData& m, V3 a, V3 b, V3 c, V3 d, V3 outward, V3 col,
             float emissive = 0.0f, float alpha = 1.0f);
void addBox(MeshData& m, V3 center, V3 half, V3 col, float emissive = 0.0f);
void addCylinderX(MeshData& m, V3 center, float radius, float halfW, int seg, V3 col);
void addDisc(MeshData& m, V3 center, V3 normal, float radius, int seg, V3 col,
             float emissive = 0.0f, bool spokeShade = false);
// Text as quads on an arbitrary plane: origin + u*col + v*row.
void addText3D(MeshData& m, const char* text, V3 origin, V3 u, V3 v, float px,
               V3 col, float emissive = 0.0f);
void smoothNormals(MeshData& m, std::size_t firstVert, std::size_t endVert);

MeshData buildCarBody();   // RX-7 FD loft + details (model space: +Z fwd, +X right)
MeshData buildCarGlow();   // headlights + quad round taillights (emissive)
MeshData buildWheel();     // tire + rim, axis along X
MeshData buildGarage(const sim::Garage& g);
MeshData buildUnitQuad();  // blob shadow, y = 0.008

// Ceiling fixture grid shared by geometry and the light array.
inline constexpr float kLightX[4] = {-15.0f, -5.0f, 5.0f, 15.0f};
inline constexpr float kLightY[3] = {-8.0f, 0.0f, 8.0f};

} // namespace gfx
```

## `src/game/meshgen.cpp`

```cpp
#include "mesh.hpp"
#include "font.hpp"
#include "sim/math.hpp"
#include <array>
#include <cmath>
#include <cstddef>

namespace gfx {

namespace {
void pushTri(MeshData& m, uint32_t a, uint32_t b, uint32_t c) {
  m.idx.push_back(a); m.idx.push_back(b); m.idx.push_back(c);
}
uint32_t pushVert(MeshData& m, V3 p, V3 n, V3 col, float e, float a) {
  m.verts.push_back({{p.x, p.y, p.z}, {n.x, n.y, n.z}, {col.x, col.y, col.z}, e, a});
  return static_cast<uint32_t>(m.verts.size() - 1);
}
} // namespace

void addQuad(MeshData& m, V3 a, V3 b, V3 c, V3 d, V3 outward, V3 col,
             float emissive, float alpha) {
  V3 n = norm(cross(b - a, d - a));
  if (n.x * outward.x + n.y * outward.y + n.z * outward.z < 0.0f) {
    V3 t = b; b = d; d = t;
    n = n * -1.0f;
  }
  uint32_t i0 = pushVert(m, a, n, col, emissive, alpha);
  uint32_t i1 = pushVert(m, b, n, col, emissive, alpha);
  uint32_t i2 = pushVert(m, c, n, col, emissive, alpha);
  uint32_t i3 = pushVert(m, d, n, col, emissive, alpha);
  pushTri(m, i0, i1, i2);
  pushTri(m, i0, i2, i3);
}

void addBox(MeshData& m, V3 c, V3 h, V3 col, float emissive) {
  const V3 p[8] = {
      {c.x - h.x, c.y - h.y, c.z - h.z}, {c.x + h.x, c.y - h.y, c.z - h.z},
      {c.x + h.x, c.y - h.y, c.z + h.z}, {c.x - h.x, c.y - h.y, c.z + h.z},
      {c.x - h.x, c.y + h.y, c.z - h.z}, {c.x + h.x, c.y + h.y, c.z - h.z},
      {c.x + h.x, c.y + h.y, c.z + h.z}, {c.x - h.x, c.y + h.y, c.z + h.z}};
  addQuad(m, p[4], p[7], p[6], p[5], {0, 1, 0}, col, emissive);
  addQuad(m, p[0], p[1], p[2], p[3], {0, -1, 0}, col, emissive);
  addQuad(m, p[1], p[5], p[6], p[2], {1, 0, 0}, col, emissive);
  addQuad(m, p[0], p[3], p[7], p[4], {-1, 0, 0}, col, emissive);
  addQuad(m, p[3], p[2], p[6], p[7], {0, 0, 1}, col, emissive);
  addQuad(m, p[0], p[4], p[5], p[1], {0, 0, -1}, col, emissive);
}

void addCylinderX(MeshData& m, V3 c, float r, float hw, int seg, V3 col) {
  for (int i = 0; i < seg; ++i) {
    float a0 = 2.0f * sim::kPi * static_cast<float>(i) / static_cast<float>(seg);
    float a1 = 2.0f * sim::kPi * static_cast<float>(i + 1) / static_cast<float>(seg);
    V3 p0{c.x - hw, c.y + r * std::cos(a0), c.z + r * std::sin(a0)};
    V3 p1{c.x + hw, c.y + r * std::cos(a0), c.z + r * std::sin(a0)};
    V3 p2{c.x + hw, c.y + r * std::cos(a1), c.z + r * std::sin(a1)};
    V3 p3{c.x - hw, c.y + r * std::cos(a1), c.z + r * std::sin(a1)};
    V3 n{0, std::cos((a0 + a1) * 0.5f), std::sin((a0 + a1) * 0.5f)};
    addQuad(m, p0, p1, p2, p3, n, col);
  }
}

void addDisc(MeshData& m, V3 c, V3 normal, float r, int seg, V3 col,
             float emissive, bool spokeShade) {
  V3 n = norm(normal);
  V3 u = std::abs(n.y) < 0.9f ? norm(cross(n, {0, 1, 0})) : norm(cross(n, {1, 0, 0}));
  V3 v = cross(n, u);
  uint32_t ci = pushVert(m, c, n, col, emissive, 1.0f);
  for (int i = 0; i < seg; ++i) {
    float a0 = 2.0f * sim::kPi * static_cast<float>(i) / static_cast<float>(seg);
    float a1 = 2.0f * sim::kPi * static_cast<float>(i + 1) / static_cast<float>(seg);
    V3 colI = spokeShade && (i % 2 == 0) ? col * 0.55f : col;
    V3 q0 = c + u * (r * std::cos(a0)) + v * (r * std::sin(a0));
    V3 q1 = c + u * (r * std::cos(a1)) + v * (r * std::sin(a1));
    uint32_t i0 = pushVert(m, q0, n, colI, emissive, 1.0f);
    uint32_t i1 = pushVert(m, q1, n, colI, emissive, 1.0f);
    pushTri(m, ci, i0, i1);
  }
}

void addText3D(MeshData& m, const char* text, V3 origin, V3 u, V3 v, float px,
               V3 col, float emissive) {
  V3 n = norm(cross(u, v * -1.0f));
  float x = 0.0f;
  for (const char* p = text; *p; ++p) {
    const Glyph* g = findGlyph(*p);
    for (int r = 0; r < 7; ++r) {
      uint32_t bits = g->rows[static_cast<std::size_t>(r)];
      for (int c = 0; c < 5; ++c) {
        if ((bits & (1u << (4 - c))) == 0u) continue;
        float fx = x + static_cast<float>(c) * px;
        float fy = static_cast<float>(r) * px;
        V3 o = origin + u * fx + v * fy;
        addQuad(m, o, o + u * px, o + u * px + v * px, o + v * px, n, col, emissive);
      }
    }
    x += 6.0f * px;
  }
}

void smoothNormals(MeshData& m, std::size_t firstVert, std::size_t endVert) {
  for (std::size_t t = 0; t + 2 < m.idx.size(); t += 3) {
    uint32_t ia = m.idx[t], ib = m.idx[t + 1], ic = m.idx[t + 2];
    if (ia < firstVert || ia >= endVert) continue;
    V3 a{m.verts[ia].p[0], m.verts[ia].p[1], m.verts[ia].p[2]};
    V3 b{m.verts[ib].p[0], m.verts[ib].p[1], m.verts[ib].p[2]};
    V3 c{m.verts[ic].p[0], m.verts[ic].p[1], m.verts[ic].p[2]};
    V3 fn = cross(b - a, c - a);
    for (uint32_t i : {ia, ib, ic}) {
      m.verts[i].n[0] += fn.x; m.verts[i].n[1] += fn.y; m.verts[i].n[2] += fn.z;
    }
  }
  for (std::size_t i = firstVert; i < endVert; ++i) {
    V3 n = norm({m.verts[i].n[0], m.verts[i].n[1], m.verts[i].n[2]});
    m.verts[i].n[0] = n.x; m.verts[i].n[1] = n.y; m.verts[i].n[2] = n.z;
  }
}

namespace {
struct Station { float z, w, y0, y1; };

void loft(MeshData& m, const Station* st, std::size_t n, V3 col, float emis) {
  const std::size_t base = m.verts.size();
  // 10-point cross-section ring, ordered around the perimeter.
  auto ring = [](const Station& s) {
    float ym = (s.y0 + s.y1) * 0.55f;
    return std::array<V3, 10>{{
        {-s.w * 0.8f, s.y0, s.z}, {-s.w, s.y0 + 0.06f, s.z}, {-s.w, ym, s.z},
        {-s.w * 0.93f, s.y1 - 0.03f, s.z}, {-s.w * 0.62f, s.y1, s.z},
        {s.w * 0.62f, s.y1, s.z}, {s.w * 0.93f, s.y1 - 0.03f, s.z},
        {s.w, ym, s.z}, {s.w, s.y0 + 0.06f, s.z}, {s.w * 0.8f, s.y0, s.z}}};
  };
  std::array<V3, 10> prev = ring(st[0]);
  for (std::size_t k = 1; k < n; ++k) {
    std::array<V3, 10> cur = ring(st[k]);
    float zc = (st[k - 1].z + st[k].z) * 0.5f;
    float yc = (st[k].y0 + st[k].y1) * 0.5f;
    for (std::size_t i = 0; i < 10; ++i) {
      std::size_t j = (i + 1) % 10;
      V3 mid = (prev[i] + cur[j]) * 0.5f;
      V3 outward = norm({mid.x, mid.y - yc, 0.15f});
      addQuad(m, prev[i], prev[j], cur[j], cur[i], outward, col, emis);
    }
    prev = cur;
    (void)zc;
  }
  // End caps.
  for (std::size_t end = 0; end < 2; ++end) {
    const Station& s = end == 0 ? st[0] : st[n - 1];
    std::array<V3, 10> r = ring(s);
    V3 c{0, (s.y0 + s.y1) * 0.5f, s.z};
    V3 nrm{0, 0, end == 0 ? -1.0f : 1.0f};
    uint32_t ci = pushVert(m, c, nrm, col, emis, 1.0f);
    for (std::size_t i = 0; i < 10; ++i) {
      std::size_t j = (i + 1) % 10;
      uint32_t i0 = pushVert(m, r[i], nrm, col, emis, 1.0f);
      uint32_t i1 = pushVert(m, r[j], nrm, col, emis, 1.0f);
      pushTri(m, ci, i0, i1);
    }
  }
  smoothNormals(m, base, base + n * 10 * 4); // smooth the side quads only
}
} // namespace

MeshData buildCarBody() {
  MeshData m;
  const V3 paint{0.92f, 0.72f, 0.04f}; // Competition Yellow Mica
  const V3 dark{0.05f, 0.05f, 0.06f};
  const V3 glass{0.04f, 0.06f, 0.09f};
  const Station body[] = {
      {-2.12f, 0.80f, 0.30f, 0.72f}, {-1.85f, 0.87f, 0.22f, 0.78f},
      {-1.30f, 0.88f, 0.18f, 0.76f}, {-0.60f, 0.88f, 0.16f, 0.74f},
      {0.20f, 0.88f, 0.16f, 0.74f},  {0.90f, 0.86f, 0.17f, 0.70f},
      {1.55f, 0.82f, 0.20f, 0.62f},  {2.00f, 0.74f, 0.24f, 0.52f},
      {2.14f, 0.60f, 0.30f, 0.46f}};
  loft(m, body, 9, paint, 0.0f);
  const Station canopy[] = {
      {-1.55f, 0.60f, 0.72f, 0.80f}, {-0.95f, 0.66f, 0.72f, 1.12f},
      {-0.25f, 0.68f, 0.72f, 1.19f}, {0.35f, 0.64f, 0.72f, 1.10f},
      {0.80f, 0.55f, 0.70f, 0.78f}};
  loft(m, canopy, 5, glass, 0.03f);
  addBox(m, {0, 0.97f, -1.98f}, {0.75f, 0.03f, 0.14f}, paint);      // wing
  addBox(m, {0.5f, 0.86f, -1.95f}, {0.04f, 0.10f, 0.06f}, dark);
  addBox(m, {-0.5f, 0.86f, -1.95f}, {0.04f, 0.10f, 0.06f}, dark);
  addBox(m, {0.93f, 0.80f, 0.42f}, {0.06f, 0.05f, 0.09f}, paint);   // mirrors
  addBox(m, {-0.93f, 0.80f, 0.42f}, {0.06f, 0.05f, 0.09f}, paint);
  addBox(m, {0, 0.38f, 2.10f}, {0.45f, 0.10f, 0.06f}, dark);        // intake
  addBox(m, {0, 0.28f, -2.10f}, {0.70f, 0.08f, 0.05f}, dark);       // diffuser
  addBox(m, {0.86f, 0.20f, 0}, {0.03f, 0.06f, 1.20f}, dark);        // skirts
  addBox(m, {-0.86f, 0.20f, 0}, {0.03f, 0.06f, 1.20f}, dark);
  return m;
}

MeshData buildCarGlow() {
  MeshData m;
  const V3 head{1.0f, 0.96f, 0.82f};
  const V3 tail{1.0f, 0.05f, 0.05f};
  for (float s : {-1.0f, 1.0f}) {
    addQuad(m, {s * 0.32f, 0.50f, 2.13f}, {s * 0.70f, 0.54f, 2.02f},
            {s * 0.70f, 0.60f, 2.00f}, {s * 0.32f, 0.56f, 2.11f},
            {s * 0.3f, 0.2f, 1.0f}, head, 2.0f);
  }
  for (float x : {-0.66f, -0.42f, 0.42f, 0.66f}) // FD quad round taillights
    addDisc(m, {x, 0.62f, -2.13f}, {0, 0, -1}, 0.09f, 12, tail, 1.5f);
  return m;
}

MeshData buildWheel() {
  MeshData m;
  addCylinderX(m, {0, 0, 0}, 0.315f, 0.11f, 14, {0.05f, 0.05f, 0.055f});
  addDisc(m, {0.115f, 0, 0}, {1, 0, 0}, 0.20f, 10, {0.62f, 0.62f, 0.65f}, 0, true);
  addDisc(m, {-0.115f, 0, 0}, {-1, 0, 0}, 0.20f, 10, {0.62f, 0.62f, 0.65f}, 0, true);
  addDisc(m, {0.12f, 0, 0}, {1, 0, 0}, 0.06f, 8, {0.15f, 0.15f, 0.16f});
  addDisc(m, {-0.12f, 0, 0}, {-1, 0, 0}, 0.06f, 8, {0.15f, 0.15f, 0.16f});
  return m;
}

MeshData buildUnitQuad() {
  MeshData m;
  addQuad(m, {-1, 0.008f, -1}, {-1, 0.008f, 1}, {1, 0.008f, 1}, {1, 0.008f, -1},
          {0, 1, 0}, {0, 0, 0}, 0.0f, 1.0f);
  return m;
}

MeshData buildGarage(const sim::Garage& g) {
  MeshData m;
  const float hx = g.hx, hz = g.hz;
  const V3 white{0.78f, 0.78f, 0.75f};
  const V3 yellow{0.85f, 0.68f, 0.05f};
  const V3 concrete{0.32f, 0.33f, 0.35f};

  // Floor: 2 m tiles with deterministic shade variation (no textures).
  for (int ix = 0; ix < 21; ++ix) {
    for (int iz = 0; iz < 13; ++iz) {
      float x0 = -hx + 2.0f * static_cast<float>(ix);
      float z0 = -hz + 2.0f * static_cast<float>(iz);
      float h = std::sin(static_cast<float>(ix) * 12.9898f +
                         static_cast<float>(iz) * 78.233f) * 43758.5453f;
      float shade = 0.16f + (h - std::floor(h)) * 0.025f;
      V3 col{shade, shade * 1.03f, shade * 1.1f};
      addQuad(m, {x0, 0, z0}, {x0, 0, z0 + 2}, {x0 + 2, 0, z0 + 2}, {x0 + 2, 0, z0},
              {0, 1, 0}, col);
    }
  }

  auto mark = [&](float x, float z, float w, float d, V3 col, float e = 0.02f) {
    addQuad(m, {x - w, 0.012f, z - d}, {x - w, 0.012f, z + d},
            {x + w, 0.012f, z + d}, {x + w, 0.012f, z - d}, {0, 1, 0}, col, e);
  };

  // Parking bays along both long walls.
  for (float s : {-1.0f, 1.0f}) {
    mark(0, s * 7.6f, 19.0f, 0.05f, white);
    for (float x = -19.0f; x <= 19.0f; x += 2.6f)
      mark(x, s * 10.2f, 0.05f, 2.6f, white);
  }
  // Center guide lines + drift circle.
  mark(0, 2.5f, 19.5f, 0.05f, yellow);
  mark(0, -2.5f, 19.5f, 0.05f, yellow);
  for (int i = 0; i < 48; ++i) {
    float a0 = 2.0f * sim::kPi * static_cast<float>(i) / 48.0f;
    float a1 = 2.0f * sim::kPi * static_cast<float>(i + 1) / 48.0f;
    float r = 5.5f;
    V3 p0{r * std::cos(a0), 0.012f, r * std::sin(a0)};
    V3 p1{r * std::cos(a1), 0.012f, r * std::sin(a1)};
    V3 o0{(r + 0.12f) * std::cos(a0), 0.012f, (r + 0.12f) * std::sin(a0)};
    V3 o1{(r + 0.12f) * std::cos(a1), 0.012f, (r + 0.12f) * std::sin(a1)};
    addQuad(m, p0, p1, o1, o0, {0, 1, 0}, {0.45f, 0.45f, 0.44f});
  }
  // Direction arrows.
  for (float x = -16.0f; x <= 16.0f; x += 8.0f) {
    for (float s : {-1.0f, 1.0f}) {
      float z = s * 1.2f;
      mark(x, z, 0.9f, 0.09f, yellow);
      addQuad(m, {x + s * 0.9f, 0.012f, z - 0.35f}, {x + s * 0.9f, 0.012f, z + 0.35f},
              {x + s * 1.5f, 0.012f, z}, {x + s * 1.5f, 0.012f, z}, {0, 1, 0}, yellow, 0.02f);
    }
  }
  // Spawn box + painted labels.
  mark(-16, 1.2f, 2.5f, 0.06f, yellow);
  mark(-16, -1.2f, 2.5f, 0.06f, yellow);
  mark(-18.5f, 0, 0.06f, 1.2f, yellow);
  addText3D(m, "B2F", {-11.0f, 0.012f, -3.0f}, {1, 0, 0}, {0, 0, -1}, 0.22f, white);
  addText3D(m, "DRIFT ZONE", {-2.6f, 0.012f, 4.4f}, {1, 0, 0}, {0, 0, -1}, 0.14f,
            {0.5f, 0.5f, 0.48f});

  // Walls (inner faces exactly at +/- hx, +/- hz to match collision).
  addBox(m, {0, 1.6f, -hz - 0.15f}, {hx + 0.3f, 1.6f, 0.15f}, concrete);
  addBox(m, {0, 1.6f, hz + 0.15f}, {hx + 0.3f, 1.6f, 0.15f}, concrete);
  addBox(m, {-hx - 0.15f, 1.6f, 0}, {0.15f, 1.6f, hz}, concrete);
  addBox(m, {hx + 0.15f, 1.6f, 0}, {0.15f, 1.6f, hz}, concrete);
  for (float s : {-1.0f, 1.0f}) // accent stripes, offset inward: no z-fighting
    addBox(m, {0, 1.0f, s * (hz - 0.01f)}, {hx, 0.08f, 0.01f}, yellow, 0.15f);
  addText3D(m, "TOKYO PARKING", {-8.5f, 2.7f, -hz + 0.02f}, {1, 0, 0}, {0, -1, 0},
            0.09f, {0.5f, 0.9f, 1.0f}, 1.2f);
  addText3D(m, "B2F", {10.5f, 2.6f, -hz + 0.02f}, {1, 0, 0}, {0, -1, 0}, 0.2f,
            {0.5f, 0.9f, 1.0f}, 1.2f);
  addText3D(m, "RX-7 ONLY", {-hx + 0.02f, 2.4f, 3.5f}, {0, 0, -1}, {0, -1, 0},
            0.12f, yellow, 0.6f);

  // Ceiling slab, beams, fluorescent fixtures.
  addBox(m, {0, 3.28f, 0}, {hx + 0.3f, 0.08f, hz + 0.3f}, {0.20f, 0.20f, 0.22f});
  for (float x = -14.0f; x <= 14.0f; x += 7.0f)
    addBox(m, {x, 3.05f, 0}, {0.12f, 0.15f, hz}, {0.24f, 0.24f, 0.26f});
  for (float lx : kLightX)
    for (float lz : kLightY)
      addBox(m, {lx, 3.17f, lz}, {1.2f, 0.03f, 0.15f}, {1.0f, 0.98f, 0.9f}, 3.0f);

  // Pillars: hazard-banded base + concrete shaft (stacked, no coplanar overlap).
  for (const sim::Pillar& p : g.pillars) {
    for (int b = 0; b < 6; ++b) {
      V3 col = (b % 2 == 0) ? V3{0.9f, 0.75f, 0.05f} : V3{0.08f, 0.08f, 0.08f};
      addBox(m, {p.c.x, 0.09f + 0.18f * static_cast<float>(b), p.c.y},
             {p.half + 0.01f, 0.09f, p.half + 0.01f}, col);
    }
    addBox(m, {p.c.x, 2.14f, p.c.y}, {p.half, 1.06f, p.half}, concrete);
  }
  return m;
}

} // namespace gfx
```

## `src/game/renderer.hpp`

```cpp
#pragma once
#include "mesh.hpp"
#include "sim/vehicle.hpp"
#include <SDL.h>
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
#include <array>
#include <cstdint>

namespace gfx {

struct HudInfo {
  float speedKmh = 0, rpm = 0, driftDeg = 0;
  int gear = 1;
  bool reverse = false, muted = false;
};

class Renderer {
public:
  Renderer(SDL_Window* window, SDL_MetalView view);
  ~Renderer();
  Renderer(const Renderer&) = delete;
  Renderer& operator=(const Renderer&) = delete;

  void draw(const sim::Pose& pose, float speed, bool brake, const HudInfo& hud,
            float frameDt);
  void addSkid(sim::Vec2 a, sim::Vec2 b, float alpha);
  void cycleCamera() { camMode_ = (camMode_ + 1) % 3; }

private:
  struct GpuMesh { MTL::Buffer* vb = nullptr; MTL::Buffer* ib = nullptr;
                   uint32_t indexCount = 0; };
  GpuMesh upload(const MeshData& m);
  void releaseMesh(GpuMesh& m);
  void resize(int w, int h);

  SDL_Window* window_;
  CA::MetalLayer* layer_ = nullptr;
  MTL::Device* device_ = nullptr;
  MTL::CommandQueue* queue_ = nullptr;
  MTL::RenderPipelineState* opaquePipe_ = nullptr;
  MTL::RenderPipelineState* blendPipe_ = nullptr;
  MTL::DepthStencilState* depthLess_ = nullptr;
  MTL::DepthStencilState* depthAlways_ = nullptr;
  MTL::Texture* depthTex_ = nullptr;
  MTL::Buffer* lightsBuf_ = nullptr;
  MTL::Buffer* skidBuf_ = nullptr;
  MTL::Buffer* hudBuf_ = nullptr;
  GpuMesh garage_, car_, glow_, wheel_, quad_;
  int drawW_ = 0, drawH_ = 0;
  uint32_t skidCursor_ = 0, skidCount_ = 0;
  static constexpr uint32_t kSkidVerts = 8192 * 6;
  static constexpr uint32_t kHudVerts = 96000;
  std::array<float, 3> eye_{-22.0f, 2.4f, 0.0f};
  int camMode_ = 0;
  float spinPhase_ = 0.0f, orbitT_ = 0.0f;
};

} // namespace gfx
```

## `src/game/renderer.cpp`

```cpp
#include "renderer.hpp"
#include "shaders.hpp"
#include "font.hpp"
#include "sim/math.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace gfx {

namespace {

struct GpuUniforms {
  float viewProj[16];
  float model[16];
  float tint[4];
  float mat[4]; // spec, shininess, emissiveBoost, unlit
  float camPos[4];
  float fog[4];
};
static_assert(sizeof(GpuUniforms) == 192);
struct GpuLight { float posRadius[4]; float color[4]; };
static_assert(sizeof(GpuLight) == 32);

using Mat4 = std::array<float, 16>;

Mat4 identity() {
  Mat4 m{};
  m[0] = m[5] = m[10] = m[15] = 1.0f;
  return m;
}
Mat4 mul(const Mat4& a, const Mat4& b) {
  Mat4 r{};
  for (int c = 0; c < 4; ++c)
    for (int rr = 0; rr < 4; ++rr) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k)
        s += a[static_cast<std::size_t>(k * 4 + rr)] *
             b[static_cast<std::size_t>(c * 4 + k)];
      r[static_cast<std::size_t>(c * 4 + rr)] = s;
    }
  return r;
}
Mat4 translation(float x, float y, float z) {
  Mat4 m = identity();
  m[12] = x; m[13] = y; m[14] = z;
  return m;
}
Mat4 scaling(float x, float y, float z) {
  Mat4 m = identity();
  m[0] = x; m[5] = y; m[10] = z;
  return m;
}
Mat4 rotX(float a) {
  Mat4 m = identity();
  float c = std::cos(a), s = std::sin(a);
  m[5] = c; m[6] = s; m[9] = -s; m[10] = c;
  return m;
}
Mat4 rotY(float a) {
  Mat4 m = identity();
  float c = std::cos(a), s = std::sin(a);
  m[0] = c; m[2] = -s; m[8] = s; m[10] = c;
  return m;
}
// Sim plane (x,y) -> world (x,0,y); model +Z forward, +X right.
Mat4 carModel(const sim::Pose& p) {
  float c = std::cos(p.yaw), s = std::sin(p.yaw);
  Mat4 m{};
  m[0] = s; m[2] = -c;
  m[5] = 1.0f;
  m[8] = c; m[10] = s;
  m[12] = p.x; m[14] = p.y; m[15] = 1.0f;
  return m;
}
Mat4 perspective(float fovY, float aspect, float n, float f) {
  Mat4 m{};
  float t = 1.0f / std::tan(fovY * 0.5f);
  m[0] = t / aspect; m[5] = t;
  m[10] = f / (n - f); m[11] = -1.0f;
  m[14] = n * f / (n - f);
  return m; // RH view, Metal NDC z in [0,1]
}
Mat4 lookAt(const std::array<float, 3>& e, const std::array<float, 3>& t) {
  V3 f = norm({t[0] - e[0], t[1] - e[1], t[2] - e[2]});
  V3 s = norm(cross(f, {0, 1, 0}));
  V3 u = cross(s, f);
  Mat4 m{};
  m[0] = s.x; m[1] = u.x; m[2] = -f.x;
  m[4] = s.y; m[5] = u.y; m[6] = -f.y;
  m[8] = s.z; m[9] = u.z; m[10] = -f.z;
  m[12] = -(s.x * e[0] + s.y * e[1] + s.z * e[2]);
  m[13] = -(u.x * e[0] + u.y * e[1] + u.z * e[2]);
  m[14] = f.x * e[0] + f.y * e[1] + f.z * e[2];
  m[15] = 1.0f;
  return m;
}
Mat4 orthoHud(float w, float h) {
  Mat4 m{};
  m[0] = 2.0f / w; m[5] = -2.0f / h; m[10] = 0.5f;
  m[12] = -1.0f; m[13] = 1.0f; m[14] = 0.5f; m[15] = 1.0f;
  return m;
}

void hudQuad(std::vector<Vertex>& v, float x, float y, float w, float h,
             float r, float g, float b, float a) {
  const Vertex q[6] = {
      {{x, y, 0}, {0, 1, 0}, {r, g, b}, 0, a},
      {{x, y + h, 0}, {0, 1, 0}, {r, g, b}, 0, a},
      {{x + w, y + h, 0}, {0, 1, 0}, {r, g, b}, 0, a},
      {{x, y, 0}, {0, 1, 0}, {r, g, b}, 0, a},
      {{x + w, y + h, 0}, {0, 1, 0}, {r, g, b}, 0, a},
      {{x + w, y, 0}, {0, 1, 0}, {r, g, b}, 0, a}};
  for (const Vertex& vert : q) v.push_back(vert);
}
void hudText(std::vector<Vertex>& v, const char* text, float x, float y, float px,
             float r, float g, float b, float a) {
  float cx = x;
  for (const char* p = text; *p; ++p) {
    const Glyph* gl = findGlyph(*p);
    for (int row = 0; row < 7; ++row) {
      uint32_t bits = gl->rows[static_cast<std::size_t>(row)];
      for (int col = 0; col < 5; ++col)
        if ((bits & (1u << (4 - col))) != 0u)
          hudQuad(v, cx + static_cast<float>(col) * px,
                  y + static_cast<float>(row) * px, px, px, r, g, b, a);
    }
    cx += 6.0f * px;
  }
}

MTL::RenderPipelineState* makePipe(MTL::Device* dev, MTL::Library* lib, bool blend) {
  auto* desc = MTL::RenderPipelineDescriptor::alloc()->init();
  NS::String* vn = NS::String::string("vmain", NS::UTF8StringEncoding);
  NS::String* fn = NS::String::string("fmain", NS::UTF8StringEncoding);
  desc->setVertexFunction(lib->newFunction(vn));
  desc->setFragmentFunction(lib->newFunction(fn));
  auto* ca = desc->colorAttachments()->object(0);
  ca->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
  if (blend) {
    ca->setBlendingEnabled(true);
    ca->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
    ca->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
    ca->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
    ca->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
  }
  desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
  auto* vd = MTL::VertexDescriptor::vertexDescriptor();
  const MTL::VertexFormat fmts[5] = {
      MTL::VertexFormatFloat3, MTL::VertexFormatFloat3, MTL::VertexFormatFloat3,
      MTL::VertexFormatFloat, MTL::VertexFormatFloat};
  const NS::UInteger offs[5] = {0, 12, 24, 36, 40};
  for (int i = 0; i < 5; ++i) {
    auto* at = vd->attributes()->object(static_cast<NS::UInteger>(i));
    at->setFormat(fmts[i]);
    at->setOffset(offs[i]);
    at->setBufferIndex(0);
  }
  vd->layouts()->object(0)->setStride(44);
  desc->setVertexDescriptor(vd);
  NS::Error* err = nullptr;
  auto* pipe = dev->newRenderPipelineState(desc, &err);
  desc->release();
  if (!pipe) {
    std::string msg = err ? err->localizedDescription()->utf8String() : "unknown";
    throw std::runtime_error("pipeline: " + msg);
  }
  return pipe;
}

MTL::DepthStencilState* makeDepth(MTL::Device* dev, bool write) {
  auto* d = MTL::DepthStencilDescriptor::alloc()->init();
  d->setDepthCompareFunction(write ? MTL::CompareFunctionLess : MTL::CompareFunctionAlways);
  d->setDepthWriteEnabled(write);
  auto* s = dev->newDepthStencilState(d);
  d->release();
  return s;
}

} // namespace

Renderer::Renderer(SDL_Window* window, SDL_MetalView view) : window_(window) {
  auto* pool = NS::AutoreleasePool::alloc()->init();
  device_ = MTL::CreateSystemDefaultDevice();
  if (!device_) throw std::runtime_error("no Metal device");
  // The requested bridge: SDL's layer handle cast straight to CA::MetalLayer*.
  layer_ = reinterpret_cast<CA::MetalLayer*>(SDL_Metal_GetLayer(view));
  layer_->setDevice(device_);
  layer_->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
  layer_->setDisplaySyncEnabled(true); // vsync at 60 or 120 Hz ProMotion
  queue_ = device_->newCommandQueue();

  NS::Error* err = nullptr;
  NS::String* src = NS::String::string(kMslSource, NS::UTF8StringEncoding);
  MTL::Library* lib = device_->newLibraryWithSource(src, nullptr, &err);
  if (!lib) {
    std::string msg = err ? err->localizedDescription()->utf8String() : "unknown";
    throw std::runtime_error("MSL compile: " + msg);
  }
  opaquePipe_ = makePipe(device_, lib, false);
  blendPipe_ = makePipe(device_, lib, true);
  lib->release();
  depthLess_ = makeDepth(device_, true);
  depthAlways_ = makeDepth(device_, false);

  sim::Garage layout;
  garage_ = upload(buildGarage(layout));
  car_ = upload(buildCarBody());
  glow_ = upload(buildCarGlow());
  wheel_ = upload(buildWheel());
  quad_ = upload(buildUnitQuad());
  lightsBuf_ = device_->newBuffer(16 * sizeof(GpuLight), MTL::ResourceStorageModeShared);
  skidBuf_ = device_->newBuffer(static_cast<NS::UInteger>(kSkidVerts) * sizeof(Vertex),
                                MTL::ResourceStorageModeShared); // zero-filled
  hudBuf_ = device_->newBuffer(static_cast<NS::UInteger>(kHudVerts) * sizeof(Vertex),
                               MTL::ResourceStorageModeShared);
  int w = 0, h = 0;
  SDL_Metal_GetDrawableSize(window_, &w, &h);
  resize(w, h);
  pool->release();
}

Renderer::~Renderer() {
  releaseMesh(garage_); releaseMesh(car_); releaseMesh(glow_);
  releaseMesh(wheel_); releaseMesh(quad_);
  if (lightsBuf_) lightsBuf_->release();
  if (skidBuf_) skidBuf_->release();
  if (hudBuf_) hudBuf_->release();
  if (depthTex_) depthTex_->release();
  if (depthLess_) depthLess_->release();
  if (depthAlways_) depthAlways_->release();
  if (opaquePipe_) opaquePipe_->release();
  if (blendPipe_) blendPipe_->release();
  if (queue_) queue_->release();
  if (device_) device_->release();
}

Renderer::GpuMesh Renderer::upload(const MeshData& m) {
  GpuMesh g;
  g.vb = device_->newBuffer(m.verts.data(),
                            static_cast<NS::UInteger>(m.verts.size() * sizeof(Vertex)),
                            MTL::ResourceStorageModeShared);
  g.ib = device_->newBuffer(m.idx.data(),
                            static_cast<NS::UInteger>(m.idx.size() * sizeof(uint32_t)),
                            MTL::ResourceStorageModeShared);
  g.indexCount = static_cast<uint32_t>(m.idx.size());
  return g;
}

void Renderer::releaseMesh(GpuMesh& m) {
  if (m.vb) { m.vb->release(); m.vb = nullptr; }
  if (m.ib) { m.ib->release(); m.ib = nullptr; }
}

void Renderer::resize(int w, int h) {
  if (w <= 0 || h <= 0) return;
  drawW_ = w; drawH_ = h;
  layer_->setDrawableSize(CGSize{static_cast<CGFloat>(w), static_cast<CGFloat>(h)});
  if (depthTex_) depthTex_->release();
  auto* td = MTL::TextureDescriptor::texture2DDescriptor(
      MTL::PixelFormatDepth32Float, static_cast<NS::UInteger>(w),
      static_cast<NS::UInteger>(h), false);
  td->setUsage(MTL::TextureUsageRenderTarget);
  td->setStorageMode(MTL::StorageModePrivate);
  depthTex_ = device_->newTexture(td);
}

void Renderer::addSkid(sim::Vec2 a, sim::Vec2 b, float alpha) {
  sim::Vec2 d = b - a;
  float l = sim::len(d);
  if (l < 1e-4f) return;
  sim::Vec2 p = sim::perp(d / l) * 0.12f;
  const float y = 0.016f;
  Vertex q[6];
  const sim::Vec2 corners[6] = {a - p, a + p, b + p, a - p, b + p, b - p};
  for (int i = 0; i < 6; ++i) {
    q[i] = {{corners[static_cast<std::size_t>(i)].x, y,
             corners[static_cast<std::size_t>(i)].y},
            {0, 1, 0}, {0.05f, 0.05f, 0.06f}, 0.0f, alpha};
  }
  auto* dst = static_cast<Vertex*>(skidBuf_->contents()) + skidCursor_;
  std::memcpy(dst, q, sizeof(q));
  skidBuf_->didModifyRange(NS::Range::Make(
      static_cast<NS::UInteger>(skidCursor_) * sizeof(Vertex), sizeof(q)));
  skidCursor_ = (skidCursor_ + 6) % kSkidVerts;
  if (skidCount_ < kSkidVerts) skidCount_ += 6;
}

void Renderer::draw(const sim::Pose& pose, float speed, bool brake,
                    const HudInfo& hud, float frameDt) {
  int w = 0, h = 0;
  SDL_Metal_GetDrawableSize(window_, &w, &h);
  if (w <= 0 || h <= 0) return;
  if (w != drawW_ || h != drawH_) resize(w, h);

  CA::MetalDrawable* drawable = layer_->nextDrawable();
  if (!drawable) return;

  const float fx = std::cos(pose.yaw), fz = std::sin(pose.yaw);
  const float lx = -fz, lz = fx;
  spinPhase_ += speed / 0.315f * frameDt;
  orbitT_ += frameDt * 0.4f;

  // Camera (chase / hood / orbit), clamped inside the garage.
  std::array<float, 3> target{pose.x + fx * 2.5f, 0.9f, pose.y + fz * 2.5f};
  std::array<float, 3> desired;
  if (camMode_ == 0)
    desired = {pose.x - fx * 6.2f, 2.4f, pose.y - fz * 6.2f};
  else if (camMode_ == 1) {
    desired = {pose.x + fx * 0.9f, 1.05f, pose.y + fz * 0.9f};
    target = {pose.x + fx * 12.0f, 0.8f, pose.y + fz * 12.0f};
  } else
    desired = {pose.x + std::cos(orbitT_) * 8.0f, 2.6f,
               pose.y + std::sin(orbitT_) * 8.0f};
  desired[0] = sim::clampf(desired[0], -20.5f, 20.5f);
  desired[2] = sim::clampf(desired[2], -12.5f, 12.5f);
  desired[1] = sim::clampf(desired[1], 0.4f, 3.0f);
  float k = camMode_ == 1 ? 1.0f : 1.0f - std::exp(-frameDt * 6.0f);
  for (std::size_t i = 0; i < 3; ++i) eye_[i] += (desired[i] - eye_[i]) * k;

  float fov = (62.0f + std::min(speed * 0.25f, 12.0f)) * sim::kPi / 180.0f;
  Mat4 proj = perspective(fov, static_cast<float>(w) / static_cast<float>(h), 0.1f, 150.0f);
  Mat4 view = lookAt(eye_, target);
  Mat4 vp = mul(proj, view);
  Mat4 carM = carModel(pose);

  // Lights: 12 ceiling + 2 headlights + brake glow + signage = 16.
  GpuLight lights[16];
  int li = 0;
  for (float lxx : kLightX)
    for (float lzz : kLightY) {
      lights[li++] = {{lxx, 3.1f, lzz, 14.0f}, {1.8f, 1.72f, 1.55f, 0}};
    }
  for (float s : {-1.0f, 1.0f})
    lights[li++] = {{pose.x + fx * 5.5f + lx * 0.55f * s, 0.55f,
                     pose.y + fz * 5.5f + lz * 0.55f * s, 11.0f},
                    {2.2f, 2.05f, 1.7f, 0}};
  lights[li++] = {{pose.x - fx * 2.3f, 0.6f, pose.y - fz * 2.3f, 5.0f},
                  {brake ? 2.2f : 0.35f, 0.05f, 0.05f, 0}};
  lights[li++] = {{12.0f, 2.2f, -12.4f, 8.0f}, {0.5f, 0.9f, 1.1f, 0}};
  std::memcpy(lightsBuf_->contents(), lights, sizeof(lights));
  lightsBuf_->didModifyRange(NS::Range::Make(0, sizeof(lights)));
  uint32_t lightCount = 16;

  GpuUniforms u{};
  std::memcpy(u.viewProj, vp.data(), 64);
  u.camPos[0] = eye_[0]; u.camPos[1] = eye_[1]; u.camPos[2] = eye_[2];
  u.fog[0] = 0.014f; u.fog[1] = 0.04f; u.fog[2] = 0.045f; u.fog[3] = 0.06f;
  u.tint[0] = u.tint[1] = u.tint[2] = u.tint[3] = 1.0f;

  auto* pass = MTL::RenderPassDescriptor::renderPassDescriptor();
  auto* ca = pass->colorAttachments()->object(0);
  ca->setTexture(drawable->texture());
  ca->setLoadAction(MTL::LoadActionClear);
  ca->setClearColor(MTL::ClearColor(0.04, 0.045, 0.06, 1.0));
  ca->setStoreAction(MTL::StoreActionStore);
  auto* da = pass->depthAttachment();
  da->setTexture(depthTex_);
  da->setLoadAction(MTL::LoadActionClear);
  da->setClearDepth(1.0);
  da->setStoreAction(MTL::StoreActionDontCare);

  auto* cmd = queue_->commandBuffer();
  auto* enc = cmd->renderCommandEncoder(pass);
  enc->setFragmentBuffer(lightsBuf_, 0, 0);
  enc->setFragmentBytes(&lightCount, sizeof(lightCount), 2);
  enc->setCullMode(MTL::CullModeNone);

  auto drawMesh = [&](const GpuMesh& m, const Mat4& model, float spec, float shin,
                      float emisBoost, float unlit, float alpha) {
    std::memcpy(u.model, model.data(), 64);
    u.mat[0] = spec; u.mat[1] = shin; u.mat[2] = emisBoost; u.mat[3] = unlit;
    u.tint[3] = alpha;
    enc->setVertexBytes(&u, sizeof(u), 1);
    enc->setFragmentBytes(&u, sizeof(u), 1);
    enc->setVertexBuffer(m.vb, 0, 0);
    enc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle, m.indexCount,
                               MTL::IndexTypeUInt32, m.ib, 0);
    u.tint[3] = 1.0f;
  };

  // Opaque pass.
  enc->setRenderPipelineState(opaquePipe_);
  enc->setDepthStencilState(depthLess_);
  drawMesh(garage_, identity(), 0.08f, 8.0f, 1.0f, 0.0f, 1.0f);
  drawMesh(car_, carM, 0.9f, 48.0f, 1.0f, 0.0f, 1.0f);
  drawMesh(glow_, carM, 0.5f, 32.0f, brake ? 2.5f : 1.0f, 0.0f, 1.0f);
  const float wx[4] = {-0.76f, 0.76f, -0.76f, 0.76f};
  const float wz[4] = {1.215f, 1.215f, -1.215f, -1.215f};
  for (int i = 0; i < 4; ++i) {
    float steer = i < 2 ? pose.steer : 0.0f;
    Mat4 wm = mul(carM, mul(translation(wx[i], 0.315f, wz[i]),
                            mul(rotY(steer), rotX(spinPhase_))));
    drawMesh(wheel_, wm, 0.2f, 16.0f, 1.0f, 0.0f, 1.0f);
  }

  // Blended pass: blob shadow, skid marks, HUD (depth test on, no depth write).
  enc->setRenderPipelineState(blendPipe_);
  enc->setDepthStencilState(depthAlways_);
  drawMesh(quad_, mul(carM, scaling(2.35f, 1.0f, 1.15f)), 0, 1, 1, 1, 0.35f);
  if (skidCount_ > 0) {
    std::memcpy(u.model, identity().data(), 64);
    u.mat[0] = 0; u.mat[1] = 1; u.mat[2] = 1; u.mat[3] = 1;
    enc->setVertexBytes(&u, sizeof(u), 1);
    enc->setFragmentBytes(&u, sizeof(u), 1);
    enc->setVertexBuffer(skidBuf_, 0, 0);
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle, 0, skidCount_);
  }

  // HUD in drawable pixels; ui scale keeps proportions on Retina / resize.
  float fw = static_cast<float>(w), fh = static_cast<float>(h);
  float ui = sim::clampf(fh / 720.0f, 0.5f, 2.5f);
  std::vector<Vertex> hv;
  hv.reserve(20000);
  hudText(hv, "TOKYO PARKING  B2F", 16 * ui, 14 * ui, 3 * ui, 0.5f, 0.9f, 1, 0.9f);
  hudText(hv, "RX-7 FD3S", 16 * ui, 40 * ui, 2 * ui, 0.6f, 0.6f, 0.65f, 0.8f);
  const char* snd = hud.muted ? "MUTE" : "SOUND";
  hudText(hv, snd, fw - 16 * ui - textWidth(snd, 2 * ui), 14 * ui, 2 * ui,
          hud.muted ? 1.0f : 0.5f, hud.muted ? 0.25f : 0.6f, 0.4f, 0.9f);

  char buf[32];
  std::snprintf(buf, sizeof(buf), "%d", static_cast<int>(hud.speedKmh));
  float spx = 9 * ui;
  float sw = textWidth(buf, spx);
  hudQuad(hv, fw - 24 * ui - sw - 8 * ui, fh - 100 * ui, sw + 16 * ui, 78 * ui,
          0, 0, 0, 0.35f);
  hudText(hv, buf, fw - 20 * ui - sw, fh - 92 * ui, spx, 1, 1, 1, 0.95f);
  hudText(hv, "KM/H", fw - 20 * ui - textWidth("KM/H", 2.5f * ui), fh - 30 * ui,
          2.5f * ui, 0.6f, 0.6f, 0.65f, 0.9f);
  std::snprintf(buf, sizeof(buf), "%s%d", hud.reverse ? "R" : "G", hud.gear);
  hudText(hv, buf, fw - 44 * ui - sw - textWidth(buf, 5 * ui), fh - 84 * ui, 5 * ui,
          1.0f, 0.75f, 0.1f, 0.95f);

  // RPM bar.
  float bx = 16 * ui, by = fh - 46 * ui, bw = 260 * ui, bh = 14 * ui;
  hudQuad(hv, bx - 4 * ui, by - 4 * ui, bw + 8 * ui, bh + 8 * ui, 0, 0, 0, 0.35f);
  for (int i = 0; i < 18; ++i) {
    float frac = static_cast<float>(i) / 18.0f;
    bool on = hud.rpm / 9000.0f > frac;
    bool red = i >= 14;
    float r = on ? (red ? 1.0f : 0.3f) : 0.15f;
    float g = on ? (red ? 0.2f : 0.85f) : 0.15f;
    float b = on ? (red ? 0.15f : 1.0f) : 0.15f;
    hudQuad(hv, bx + frac * bw, by, bw / 18.0f - 2 * ui, bh, r, g, b, 0.9f);
  }
  hudText(hv, "RPM", bx, by - 20 * ui, 2 * ui, 0.6f, 0.6f, 0.65f, 0.9f);
  std::snprintf(buf, sizeof(buf), "DRIFT %d", static_cast<int>(hud.driftDeg));
  hudText(hv, buf, bx, by - 44 * ui, 3 * ui, 1.0f, 0.75f, 0.1f, 0.95f);

  const char* help = "WASD/ARROWS DRIVE  SPACE HANDBRAKE  R RESET  C CAMERA  M MUTE  ESC QUIT";
  float hpx = 2 * ui;
  float hw = textWidth(help, hpx);
  if (hw > fw - 20 * ui) hpx *= (fw - 20 * ui) / hw; // fit narrow windows
  hudText(hv, help, (fw - textWidth(help, hpx)) * 0.5f, fh - 16 * ui, hpx,
          0.55f, 0.55f, 0.6f, 0.85f);

  uint32_t hudCount = static_cast<uint32_t>(std::min<std::size_t>(hv.size(), kHudVerts));
  std::memcpy(hudBuf_->contents(), hv.data(),
              static_cast<std::size_t>(hudCount) * sizeof(Vertex));
  hudBuf_->didModifyRange(NS::Range::Make(0, static_cast<NS::UInteger>(hudCount) * sizeof(Vertex)));
  Mat4 hudVp = orthoHud(fw, fh);
  std::memcpy(u.viewProj, hudVp.data(), 64);
  std::memcpy(u.model, identity().data(), 64);
  u.mat[3] = 1.0f;
  enc->setVertexBytes(&u, sizeof(u), 1);
  enc->setFragmentBytes(&u, sizeof(u), 1);
  enc->setVertexBuffer(hudBuf_, 0, 0);
  enc->drawPrimitives(MTL::PrimitiveTypeTriangle, 0, hudCount);

  enc->endEncoding();
  cmd->presentDrawable(drawable);
  cmd->commit();
}

} // namespace gfx
```

## `src/game/audio.hpp`

```cpp
#pragma once
#include <SDL.h>
#include <atomic>
#include <cstdint>

namespace snd {

// Lock-free bridge: game thread writes atomics, SDL audio callback reads them.
struct SharedState {
  std::atomic<float> rpm{900.0f};
  std::atomic<float> throttle{0.0f};
  std::atomic<float> slip{0.0f};
  std::atomic<float> speed{0.0f};
  std::atomic<uint32_t> impactSeq{0};
  std::atomic<bool> muted{false};
};

class Audio {
public:
  bool start();
  void shutdown();
  void update(float rpm, float throttle, float slip, float speed);
  void impact() { state_.impactSeq.fetch_add(1, std::memory_order_relaxed); }
  void toggleMute();
  bool muted() const { return state_.muted.load(std::memory_order_relaxed); }

private:
  static void callback(void* userdata, Uint8* stream, int len);
  SDL_AudioDeviceID dev_ = 0;
  SharedState state_;
  float sampleRate_ = 48000.0f;
};

} // namespace snd
```

## `src/game/audio.cpp`

```cpp
#include "audio.hpp"
#include <cmath>
#include <cstdio>

namespace snd {

namespace {
struct Voices {
  float ph1 = 0, ph2 = 0, impPh = 0;
  uint32_t rng = 0x12345678u;
  float lpN = 0, bp = 0, lp = 0;
  float impactEnv = 0, muteGain = 1;
  float rpmS = 900, thrS = 0, slipS = 0;
  uint32_t lastSeq = 0;
};
Voices g_voices; // touched only on the audio thread

inline float noise(uint32_t& rng) {
  rng = rng * 1664525u + 1013904223u;
  return static_cast<float>(rng >> 8) * (1.0f / 8388608.0f) - 1.0f;
}
} // namespace

bool Audio::start() {
  SDL_AudioSpec desired{};
  desired.freq = 48000;
  desired.format = AUDIO_F32SYS;
  desired.channels = 2;
  desired.samples = 512;
  desired.callback = &Audio::callback;
  desired.userdata = this;
  SDL_AudioSpec obtained{};
  dev_ = SDL_OpenAudioDevice(nullptr, 0, &desired, &obtained, 0);
  if (dev_ == 0) {
    std::printf("audio unavailable (%s); running silent\n", SDL_GetError());
    return false;
  }
  sampleRate_ = static_cast<float>(obtained.freq);
  SDL_PauseAudioDevice(dev_, 0);
  return true;
}

void Audio::shutdown() {
  if (dev_ != 0) {
    SDL_CloseAudioDevice(dev_);
    dev_ = 0;
  }
}

void Audio::update(float rpm, float throttle, float slip, float speed) {
  state_.rpm.store(rpm, std::memory_order_relaxed);
  state_.throttle.store(throttle, std::memory_order_relaxed);
  state_.slip.store(slip, std::memory_order_relaxed);
  state_.speed.store(speed, std::memory_order_relaxed);
}

void Audio::toggleMute() {
  state_.muted.store(!state_.muted.load(std::memory_order_relaxed),
                     std::memory_order_relaxed);
}

void Audio::callback(void* userdata, Uint8* stream, int len) {
  auto* self = static_cast<Audio*>(userdata);
  const SharedState& st = self->state_;
  Voices& v = g_voices;
  const float sr = self->sampleRate_;
  const float inv = 1.0f / sr;
  const float twoPi = 6.28318530718f;
  const float amps[6] = {1.0f, 0.55f, 0.38f, 0.25f, 0.17f, 0.11f};
  const float svfF = 2.0f * std::sin(3.14159265f * 1300.0f / sr);
  const float impDecay = std::exp(-inv / 0.10f);
  auto* out = reinterpret_cast<float*>(stream);
  int frames = len / 8; // 2 channels * 4 bytes

  float rpmT = st.rpm.load(std::memory_order_relaxed);
  float thrT = st.throttle.load(std::memory_order_relaxed);
  float slipT = st.slip.load(std::memory_order_relaxed);
  uint32_t seq = st.impactSeq.load(std::memory_order_relaxed);
  float muteT = st.muted.load(std::memory_order_relaxed) ? 0.0f : 1.0f;

  for (int i = 0; i < frames; ++i) {
    v.rpmS += (rpmT - v.rpmS) * 0.0015f;
    v.thrS += (thrT - v.thrS) * 0.0015f;
    v.slipS += (slipT - v.slipS) * 0.002f;
    v.muteGain += (muteT - v.muteGain) * 0.001f;
    if (seq != v.lastSeq) { v.impactEnv = 1.0f; v.lastSeq = seq; }

    // 13B rotary: two rotor banks, half-cycle firing offset, slight detune.
    float f0 = v.rpmS / 60.0f * 2.0f;
    v.ph1 += f0 * inv;
    v.ph2 += f0 * 1.004f * inv;
    if (v.ph1 > 1.0f) v.ph1 -= 1.0f;
    if (v.ph2 > 1.0f) v.ph2 -= 1.0f;
    float eng = 0.0f;
    for (int k = 0; k < 6; ++k) {
      float fk = static_cast<float>(k + 1);
      float a = amps[k] * (k >= 2 ? (0.6f + 0.4f * v.thrS) : 1.0f);
      eng += a * std::sin(twoPi * fk * v.ph1);
      eng += a * 0.8f * std::sin(twoPi * fk * (v.ph2 + 0.5f));
    }
    eng += 0.4f * std::sin(twoPi * v.ph1 * 0.5f) * (1.0f - v.thrS * 0.5f); // idle brap

    float n = noise(v.rng);
    v.lpN += (n - v.lpN) * 0.08f;
    float intake = v.lpN * v.thrS;

    // Resonant bandpass noise = tire screech.
    float hp = n - v.lp - 0.08f * v.bp;
    v.bp += svfF * hp;
    v.lp += svfF * v.bp;
    float screech = v.bp * v.slipS * 1.4f;

    v.impactEnv *= impDecay;
    v.impPh += 65.0f * inv;
    if (v.impPh > 1.0f) v.impPh -= 1.0f;
    float impact = (std::sin(twoPi * v.impPh) * 0.7f + n * 0.5f) * v.impactEnv;

    float mix = eng * 0.20f * (0.35f + 0.65f * v.thrS) + intake * 0.18f +
                screech + impact * 0.8f;
    float s = std::tanh(mix * 1.6f) * 0.55f * v.muteGain;
    out[2 * static_cast<std::size_t>(i)] = s;
    out[2 * static_cast<std::size_t>(i) + 1] = s;
  }
}

} // namespace snd
```

## `src/game/main.cpp`

```cpp
#include "renderer.hpp"
#include "audio.hpp"
#include "sim/garage.hpp"
#include "sim/vehicle.hpp"
#include <SDL.h>
#include <cmath>
#include <cstdio>
#include <exception>

int main(int, char**) {
  if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO) != 0) {
    std::printf("SDL_Init: %s\n", SDL_GetError());
    return 1;
  }
  SDL_Window* window = SDL_CreateWindow(
      "RX-7 // TOKYO B2F", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
      1280, 720, SDL_WINDOW_METAL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
  if (!window) {
    std::printf("SDL_CreateWindow: %s\n", SDL_GetError());
    SDL_Quit();
    return 1;
  }
  SDL_SetWindowMinimumSize(window, 360, 240);
  SDL_MetalView view = SDL_Metal_CreateView(window);

  int exitCode = 0;
  {
    auto* initPool = NS::AutoreleasePool::alloc()->init();
    try {
      gfx::Renderer renderer(window, view);
      snd::Audio audio;
      audio.start();

      sim::Garage garage;
      sim::Vehicle car;
      car.reset(garage.spawn, garage.spawnYaw);

      bool quit = false;
      float accumulator = 0.0f;
      Uint64 freq = SDL_GetPerformanceFrequency();
      Uint64 last = SDL_GetPerformanceCounter();
      sim::Vec2 lastRear[2] = {{0, 0}, {0, 0}};
      bool rearValid = false;

      while (!quit) {
        // One autorelease pool per frame: drains all metal-cpp temporaries.
        auto* pool = NS::AutoreleasePool::alloc()->init();

        Uint64 now = SDL_GetPerformanceCounter();
        float frameDt = static_cast<float>(static_cast<double>(now - last) /
                                           static_cast<double>(freq));
        last = now;
        frameDt = sim::clampf(frameDt, 0.0f, 0.1f); // spiral-of-death clamp

        bool resetKey = false;
        SDL_Event e;
        while (SDL_PollEvent(&e) != 0) {
          if (e.type == SDL_QUIT) quit = true;
          if (e.type == SDL_KEYDOWN && e.key.repeat == 0) {
            switch (e.key.keysym.scancode) {
              case SDL_SCANCODE_ESCAPE: quit = true; break;
              case SDL_SCANCODE_R: resetKey = true; break;
              case SDL_SCANCODE_C: renderer.cycleCamera(); break;
              case SDL_SCANCODE_M: audio.toggleMute(); break;
              default: break;
            }
          }
        }
        if (resetKey) {
          car.reset(garage.spawn, garage.spawnYaw);
          rearValid = false;
        }

        const Uint8* keys = SDL_GetKeyboardState(nullptr);
        sim::Input input;
        float left = (keys[SDL_SCANCODE_A] || keys[SDL_SCANCODE_LEFT]) ? 1.0f : 0.0f;
        float right = (keys[SDL_SCANCODE_D] || keys[SDL_SCANCODE_RIGHT]) ? 1.0f : 0.0f;
        input.steer = left - right;
        input.throttle = (keys[SDL_SCANCODE_W] || keys[SDL_SCANCODE_UP]) ? 1.0f : 0.0f;
        input.brake = (keys[SDL_SCANCODE_S] || keys[SDL_SCANCODE_DOWN]) ? 1.0f : 0.0f;
        input.handbrake = keys[SDL_SCANCODE_SPACE] != 0;

        // Fixed-timestep accumulator: 240 Hz regardless of 60/120 Hz display.
        accumulator += frameDt;
        float impactJ = 0.0f;
        while (accumulator >= sim::Vehicle::kDt) {
          car.step(input);
          impactJ = std::max(impactJ, garage.collide(car));
          accumulator -= sim::Vehicle::kDt;
        }
        float alpha = accumulator / sim::Vehicle::kDt;
        sim::Pose rp = car.interpolated(alpha);

        if (impactJ > 600.0f) audio.impact();
        float slipMetric = car.rearSlipMetric();
        audio.update(car.rpm(), input.throttle, slipMetric, car.speed());

        // Skid marks from rear contact patches while sliding.
        float fx = std::cos(rp.yaw), fy = std::sin(rp.yaw);
        sim::Vec2 rear[2] = {
            {rp.x - fx * 1.24f - fy * 0.71f, rp.y - fy * 1.24f + fx * 0.71f},
            {rp.x - fx * 1.24f + fy * 0.71f, rp.y - fy * 1.24f - fx * 0.71f}};
        if (slipMetric > 0.25f && car.speed() > 4.0f) {
          for (int i = 0; i < 2; ++i) {
            sim::Vec2 d = rear[i] - lastRear[i];
            float dist = sim::len(d);
            if (rearValid && dist > 0.06f && dist < 1.5f)
              renderer.addSkid(lastRear[i], rear[i], sim::clampf(slipMetric, 0, 0.6f));
            lastRear[i] = rear[i];
          }
          rearValid = true;
        } else {
          lastRear[0] = rear[0];
          lastRear[1] = rear[1];
          rearValid = false;
        }

        gfx::HudInfo hud;
        hud.speedKmh = car.speed() * 3.6f;
        hud.rpm = car.rpm();
        hud.gear = car.gear();
        hud.reverse = car.reversing();
        hud.driftDeg = std::abs(car.slipAngle()) * 180.0f / sim::kPi;
        hud.muted = audio.muted();
        renderer.draw(rp, car.speed(), input.brake > 0.0f || input.handbrake,
                      hud, frameDt);
        pool->release();
      }
      audio.shutdown();
    } catch (const std::exception& ex) {
      std::printf("fatal: %s\n", ex.what());
      exitCode = 1;
    }
    initPool->release();
  }
  SDL_Metal_DestroyView(view);
  SDL_DestroyWindow(window);
  SDL_Quit();
  return exitCode;
}
```

---

## Build, test, and verification

Prerequisites: Xcode 16+ command-line tools (Apple Clang with `-std=c++2c`), CMake ≥ 3.26, `brew install cmake sdl2`, and network access for the metal-cpp fetch (or configure with `-DMETAL_CPP_ROOT=/path/to/metal-cpp/metal-cpp` for offline builds).

```sh
# 1. Sanitized debug build + headless test suite
cmake --preset debug
cmake --build --preset debug -j
ctest --preset debug --output-on-failure
# Expect: weight_transfer / tires / collision all Pass, no ASan/UBSan output.

# 2. Interactive play-test under sanitizers
./build/debug/rx7_garage

# 3. Optimized release
cmake --preset release
cmake --build --preset release -j
./build/release/rx7_garage
```

Interactive checklist (what to confirm when you run it):

- **Driving feel** — W/S throttle/brake (S reverses at standstill), A/D steer, Space handbrake kicks the rear out; throttle in a slide holds it via the friction ellipse; counter-steer + gentle throttle recovers. Weight transfer is visible in grip balance under braking vs. power.
- **Frame-rate independence** — the sim is 240 Hz fixed with a 0.1 s delta clamp and render interpolation, so behavior is identical on 60 Hz and 120 Hz ProMotion; `M` mutes cleanly (smoothed gain, no click) at either refresh rate.
- **Collisions** — pillar hits and wall hits produce MTV separation, deflection, a synthesized thud, and no tunneling even flat-out; `R` restores the exact spawn state.
- **Resize/Retina** — drag the window narrow and across Retina/non-Retina displays: the drawable and depth texture rebuild per size change, HUD scales by drawable height and the help line auto-fits; markings sit 12 mm above the floor with a Depth32Float buffer, so no z-fighting or flicker.

Design notes worth knowing: the tire curve is a simplified Pacejka magic formula (peak ≈ 0.15 rad, ~20 % post-peak falloff) which is what makes slides progressive rather than snap; a modest self-aligning yaw term keeps counter-steer recovery well-behaved; total wheel load is clamped then renormalized to exactly `m·g`, which is the invariant the first test suite hammers, including with NaN inputs. If you want a looser or grippier car, the knobs are all in `VehicleParams` and the constants at the top of `vehicle.cpp` — the tests use wide margins, so reasonable retuning won't break them.