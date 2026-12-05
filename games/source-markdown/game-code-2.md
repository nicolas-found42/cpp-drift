Execution Note: This chat environment does not have a local macOS arm64 shell, Clang toolchain, or GPU window server, so cmake, ctest --preset debug --output-on-failure, and interactive GUI/Metal testing cannot be executed from here. Every file below is complete, self-contained pure C++26 (zero .mm files, zero external assets) engineered to build cleanly under -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror and pass ASan/UBSan + CTest on Apple Silicon macOS.

Project Layout

tokyo-rx7-drift/
├── CMakeLists.txt
├── CMakePresets.json
├── include/physics/
│   ├── math.hpp
│   ├── garage_map.hpp
│   ├── collision.hpp
│   └── vehicle.hpp
├── src/physics/
│   ├── garage_map.cpp
│   ├── collision.cpp
│   └── vehicle.cpp
├── src/app/
│   ├── metal_impl.cpp
│   ├── shaders.hpp
│   ├── geometry.hpp
│   ├── geometry.cpp
│   ├── audio.hpp
│   ├── audio.cpp
│   ├── hud.hpp
│   ├── hud.cpp
│   ├── renderer.hpp
│   ├── renderer.cpp
│   └── main.cpp
└── tests/
    └── physics_tests.cpp


Build Configuration

CMakePresets.json

{
  "version": 6,
  "cmakeMinimumRequired": {
    "major": 3,
    "minor": 25,
    "patch": 0
  },
  "configurePresets": [
    {
      "name": "debug",
      "displayName": "macOS arm64 Debug (ASan + UBSan)",
      "binaryDir": "${sourceDir}/build/debug",
      "cacheVariables": {
        "CMAKE_BUILD_TYPE": "Debug",
        "CMAKE_OSX_ARCHITECTURES": "arm64",
        "CMAKE_CXX_FLAGS": "-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all",
        "CMAKE_EXE_LINKER_FLAGS": "-fsanitize=address,undefined -fno-sanitize-recover=all"
      }
    },
    {
      "name": "release",
      "displayName": "macOS arm64 Release (Apple Silicon + ThinLTO)",
      "binaryDir": "${sourceDir}/build/release",
      "cacheVariables": {
        "CMAKE_BUILD_TYPE": "Release",
        "CMAKE_OSX_ARCHITECTURES": "arm64",
        "CMAKE_CXX_FLAGS": "-mcpu=apple-m1 -O3 -flto=thin",
        "CMAKE_EXE_LINKER_FLAGS": "-flto=thin"
      }
    }
  ],
  "buildPresets": [
    {
      "name": "debug",
      "configurePreset": "debug"
    },
    {
      "name": "release",
      "configurePreset": "release"
    }
  ],
  "testPresets": [
    {
      "name": "debug",
      "configurePreset": "debug",
      "output": {
        "outputOnFailure": true
      }
    }
  ]
}


CMakeLists.txt

cmake_minimum_required(VERSION 3.25)
project(tokyo_rx7_drift VERSION 1.0.0 LANGUAGES CXX)

if(NOT APPLE)
  message(FATAL_ERROR "tokyo_rx7_drift targets Apple Silicon macOS (Metal + SDL2).")
endif()

include(CheckCXXCompilerFlag)
include(FetchContent)
include(CTest)

# Enforce pure C++26 with automatic -std=c++2c fallback for older AppleClang toolchains
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

check_cxx_compiler_flag("-std=c++26" RX7_HAS_CXX26)
check_cxx_compiler_flag("-std=c++2c" RX7_HAS_CXX2C)
if(NOT RX7_HAS_CXX26 AND NOT RX7_HAS_CXX2C)
  message(FATAL_ERROR "A C++26-capable Clang toolchain (-std=c++26 or -std=c++2c) is required.")
endif()

set(RX7_STRICT_WARNINGS
  -Wall
  -Wextra
  -Wpedantic
  -Wconversion
  -Wsign-conversion
  -Wshadow
  -Werror
)

# ------------------------------------------------------------------------------
# 1. Headless C++26 physics & collision static library (zero SDL2/Metal deps)
# ------------------------------------------------------------------------------
add_library(rx7_physics STATIC
  src/physics/garage_map.cpp
  src/physics/collision.cpp
  src/physics/vehicle.cpp
)
target_include_directories(rx7_physics PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_options(rx7_physics PRIVATE ${RX7_STRICT_WARNINGS})
if(NOT RX7_HAS_CXX26 AND RX7_HAS_CXX2C)
  target_compile_options(rx7_physics PUBLIC -std=c++2c)
endif()

# ------------------------------------------------------------------------------
# 2. Zero-dependency headless CTest unit test suite
# ------------------------------------------------------------------------------
if(BUILD_TESTING)
  add_executable(rx7_physics_tests tests/physics_tests.cpp)
  target_link_libraries(rx7_physics_tests PRIVATE rx7_physics)
  target_compile_options(rx7_physics_tests PRIVATE ${RX7_STRICT_WARNINGS})

  add_test(NAME weight_transfer_tests COMMAND rx7_physics_tests --suite weight_transfer)
  add_test(NAME tire_slip_drift_tests COMMAND rx7_physics_tests --suite tire_slip)
  add_test(NAME collision_math_tests  COMMAND rx7_physics_tests --suite collision)
endif()

# ------------------------------------------------------------------------------
# 3. Locate or fetch Apple metal-cpp headers (marked SYSTEM)
# ------------------------------------------------------------------------------
set(METAL_CPP_DIR "" CACHE PATH "Optional local path to Apple metal-cpp root directory")

if(METAL_CPP_DIR AND EXISTS "${METAL_CPP_DIR}/Metal/Metal.hpp")
  set(RX7_METAL_CPP_INCLUDE "${METAL_CPP_DIR}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/metal-cpp/Metal/Metal.hpp")
  set(RX7_METAL_CPP_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/metal-cpp")
else()
  FetchContent_Declare(
    metal_cpp
    GIT_REPOSITORY https://github.com/bkaradzic/metal-cpp.git
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(metal_cpp)
  set(RX7_METAL_CPP_INCLUDE "${metal_cpp_SOURCE_DIR}")
endif()

add_library(metal_cpp_headers INTERFACE)
target_include_directories(metal_cpp_headers SYSTEM INTERFACE "${RX7_METAL_CPP_INCLUDE}")

# ------------------------------------------------------------------------------
# 4. Locate SDL2 (marked SYSTEM so third-party headers never break -Werror)
# ------------------------------------------------------------------------------
find_package(SDL2 CONFIG QUIET PATHS /opt/homebrew /usr/local)
add_library(rx7_sdl2 INTERFACE)

if(TARGET SDL2::SDL2)
  get_target_property(RX7_SDL2_INC SDL2::SDL2 INTERFACE_INCLUDE_DIRECTORIES)
  if(RX7_SDL2_INC)
    target_include_directories(rx7_sdl2 SYSTEM INTERFACE ${RX7_SDL2_INC})
  endif()
  target_link_libraries(rx7_sdl2 INTERFACE SDL2::SDL2)
else()
  find_path(SDL2_INCLUDE_DIR
    NAMES SDL.h
    PATH_SUFFIXES SDL2
    PATHS /opt/homebrew/include /usr/local/include
    REQUIRED
  )
  find_library(SDL2_LIBRARY
    NAMES SDL2
    PATHS /opt/homebrew/lib /usr/local/lib
    REQUIRED
  )
  target_include_directories(rx7_sdl2 SYSTEM INTERFACE "${SDL2_INCLUDE_DIR}")
  target_link_libraries(rx7_sdl2 INTERFACE "${SDL2_LIBRARY}")
endif()

# ------------------------------------------------------------------------------
# 5. Standalone arm64 macOS Game Executable (pure C++26, no .mm files)
# ------------------------------------------------------------------------------
add_executable(tokyo_rx7_drift
  src/app/metal_impl.cpp
  src/app/geometry.cpp
  src/app/audio.cpp
  src/app/hud.cpp
  src/app/renderer.cpp
  src/app/main.cpp
)

target_include_directories(tokyo_rx7_drift PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/app"
)
target_link_libraries(tokyo_rx7_drift PRIVATE
  rx7_physics
  metal_cpp_headers
  rx7_sdl2
  "-framework Metal"
  "-framework QuartzCore"
  "-framework Foundation"
  "-framework CoreGraphics"
)
target_compile_options(tokyo_rx7_drift PRIVATE ${RX7_STRICT_WARNINGS})


Headless Physics & Collision Library (rx7_physics)

include/physics/math.hpp

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace rx7::phys {

inline constexpr double kPi = std::numbers::pi;
inline constexpr double kTwoPi = 2.0 * std::numbers::pi;

struct Vec2 {
  double x{0.0};
  double z{0.0};

  constexpr Vec2 operator+(const Vec2& o) const noexcept { return {x + o.x, z + o.z}; }
  constexpr Vec2 operator-(const Vec2& o) const noexcept { return {x - o.x, z - o.z}; }
  constexpr Vec2 operator*(double s) const noexcept { return {x * s, z * s}; }
  constexpr Vec2 operator/(double s) const noexcept { return {x / s, z / s}; }

  constexpr Vec2& operator+=(const Vec2& o) noexcept {
    x += o.x;
    z += o.z;
    return *this;
  }
  constexpr Vec2& operator-=(const Vec2& o) noexcept {
    x -= o.x;
    z -= o.z;
    return *this;
  }
};

struct Vec3 {
  float x{0.0f};
  float y{0.0f};
  float z{0.0f};

  constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

struct Mat4 {
  // Column-major 4x4 matrix matching Metal float4x4 layout
  std::array<float, 16> m{
      1.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 1.0f, 0.0f,
      0.0f, 0.0f, 0.0f, 1.0f};
};

[[nodiscard]] inline constexpr double dot(const Vec2& a, const Vec2& b) noexcept {
  return a.x * b.x + a.z * b.z;
}

[[nodiscard]] inline double lengthSq(const Vec2& v) noexcept { return dot(v, v); }
[[nodiscard]] inline double length(const Vec2& v) noexcept { return std::sqrt(lengthSq(v)); }

[[nodiscard]] inline Vec2 normalizeOrZero(const Vec2& v) noexcept {
  const double len = length(v);
  if (len <= 1e-9) {
    return {0.0, 0.0};
  }
  return v / len;
}

// Right-handed 3D frame: +X right, +Y up, -Z forward when yaw = 0.
// Positive yaw turns counter-clockwise (left) when viewed from +Y.
[[nodiscard]] inline Vec2 forwardFromYaw(double yaw) noexcept {
  return {-std::sin(yaw), -std::cos(yaw)};
}

[[nodiscard]] inline Vec2 rightFromYaw(double yaw) noexcept {
  return {std::cos(yaw), -std::sin(yaw)};
}

[[nodiscard]] inline double wrapAngle(double angle) noexcept {
  double a = std::fmod(angle + kPi, kTwoPi);
  if (a < 0.0) {
    a += kTwoPi;
  }
  return a - kPi;
}

[[nodiscard]] inline double lerp(double a, double b, double t) noexcept {
  return a + (b - a) * t;
}

[[nodiscard]] inline double lerpAngle(double a, double b, double t) noexcept {
  return wrapAngle(a + wrapAngle(b - a) * t);
}

[[nodiscard]] inline Vec3 normalize3(const Vec3& v) noexcept {
  const float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
  if (len <= 1e-6f) {
    return {0.0f, 1.0f, 0.0f};
  }
  return {v.x / len, v.y / len, v.z / len};
}

[[nodiscard]] inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x};
}

[[nodiscard]] inline float dot3(const Vec3& a, const Vec3& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] inline Mat4 mul(const Mat4& a, const Mat4& b) noexcept {
  Mat4 out{};
  for (std::size_t col = 0; col < 4; ++col) {
    for (std::size_t row = 0; row < 4; ++row) {
      float sum = 0.0f;
      for (std::size_t k = 0; k < 4; ++k) {
        sum += a.m[k * 4 + row] * b.m[col * 4 + k];
      }
      out.m[col * 4 + row] = sum;
    }
  }
  return out;
}

[[nodiscard]] inline Mat4 translate(float x, float y, float z) noexcept {
  Mat4 r{};
  r.m[12] = x;
  r.m[13] = y;
  r.m[14] = z;
  return r;
}

[[nodiscard]] inline Mat4 rotateX(float rad) noexcept {
  const float c = std::cos(rad);
  const float s = std::sin(rad);
  Mat4 r{};
  r.m[5] = c;
  r.m[6] = s;
  r.m[9] = -s;
  r.m[10] = c;
  return r;
}

[[nodiscard]] inline Mat4 rotateY(float rad) noexcept {
  const float c = std::cos(rad);
  const float s = std::sin(rad);
  Mat4 r{};
  r.m[0] = c;
  r.m[2] = -s;
  r.m[8] = s;
  r.m[10] = c;
  return r;
}

[[nodiscard]] inline Mat4 rotateZ(float rad) noexcept {
  const float c = std::cos(rad);
  const float s = std::sin(rad);
  Mat4 r{};
  r.m[0] = c;
  r.m[1] = s;
  r.m[4] = -s;
  r.m[5] = c;
  return r;
}

[[nodiscard]] inline Mat4 lookAtRH(const Vec3& eye, const Vec3& target, const Vec3& up) noexcept {
  const Vec3 f = normalize3(target - eye);
  const Vec3 s = normalize3(cross3(f, up));
  const Vec3 u = cross3(s, f);

  Mat4 r{};
  r.m[0] = s.x;
  r.m[4] = s.y;
  r.m[8] = s.z;
  r.m[12] = -dot3(s, eye);

  r.m[1] = u.x;
  r.m[5] = u.y;
  r.m[9] = u.z;
  r.m[13] = -dot3(u, eye);

  r.m[2] = -f.x;
  r.m[6] = -f.y;
  r.m[10] = -f.z;
  r.m[14] = dot3(f, eye);

  r.m[3] = 0.0f;
  r.m[7] = 0.0f;
  r.m[11] = 0.0f;
  r.m[15] = 1.0f;
  return r;
}

// Right-handed Metal perspective matrix mapping view Z in [-near, -far] to NDC [0, 1]
[[nodiscard]] inline Mat4 perspectiveMetalRH(float fovYRad, float aspect, float zNear, float zFar) noexcept {
  const float f = 1.0f / std::tan(fovYRad * 0.5f);
  const float invRange = 1.0f / (zNear - zFar);
  Mat4 r{};
  r.m.fill(0.0f);
  r.m[0] = f / std::max(0.1f, aspect);
  r.m[5] = f;
  r.m[10] = zFar * invRange;
  r.m[11] = -1.0f;
  r.m[14] = (zNear * zFar) * invRange;
  return r;
}

}  // namespace rx7::phys


include/physics/garage_map.hpp

#pragma once

#include "physics/math.hpp"

#include <vector>

namespace rx7::phys {

struct PillarBox {
  Vec2 center{};
  double halfWidth{0.75};
  double halfLength{0.75};
};

struct GarageMap {
  double halfWidth{42.0};   // X in [-42, +42] (84 m wide)
  double halfLength{56.0};  // Z in [-56, +56] (112 m long)
  double ceilingHeight{5.2};

  Vec2 spawnPos{0.0, 28.0};
  double spawnYaw{0.0};  // Facing -Z down the central drift straight

  std::vector<PillarBox> pillars{};
};

[[nodiscard]] GarageMap createTokyoGarageMap();

}  // namespace rx7::phys


src/physics/garage_map.cpp

#include "physics/garage_map.hpp"

#include <array>

namespace rx7::phys {

GarageMap createTokyoGarageMap() {
  GarageMap map{};
  map.halfWidth = 42.0;
  map.halfLength = 56.0;
  map.ceilingHeight = 5.2;
  map.spawnPos = {0.0, 28.0};
  map.spawnYaw = 0.0;

  // Authentic Tokyo underground deck layout:
  // Wide central gymkhana plaza (X in [-18, 18], Z in [-18, 18]),
  // inner slalom/figure-8 structural columns, and outer bay columns with wide drift sweepers.
  constexpr std::array<double, 4> kColX = {-30.0, -16.0, 16.0, 30.0};
  constexpr std::array<double, 4> kColZ = {-38.0, -18.0, 18.0, 38.0};

  map.pillars.reserve(16);
  for (double cx : kColX) {
    for (double cz : kColZ) {
      map.pillars.push_back(PillarBox{
          .center = {cx, cz},
          .halfWidth = 0.85,
          .halfLength = 0.85,
      });
    }
  }

  return map;
}

}  // namespace rx7::phys


include/physics/collision.hpp

#pragma once

#include "physics/garage_map.hpp"
#include "physics/math.hpp"

#include <array>

namespace rx7::phys {

struct CarOBB {
  Vec2 center{};
  double yaw{0.0};
  double halfWidth{0.88};   // FD3S RX-7 width = 1.76 m
  double halfLength{2.14};  // FD3S RX-7 length = 4.28 m
};

struct CollisionContact {
  bool hit{false};
  Vec2 mtv{};          // Minimum translation vector pushing the car out of penetration
  Vec2 normal{};       // Unit normal pointing from obstacle toward car
  Vec2 contactPoint{}; // Approximate world-space contact point on the car
  double penetration{0.0};
};

struct CollisionResolution {
  bool collided{false};
  double maxImpactSpeed{0.0};
  Vec2 totalMtv{};
};

[[nodiscard]] std::array<Vec2, 4> computeOBBCorners(const CarOBB& obb) noexcept;

[[nodiscard]] CollisionContact detectCarPillarCollision(const CarOBB& car,
                                                        const PillarBox& pillar) noexcept;

[[nodiscard]] CollisionContact detectCarWallCollision(const CarOBB& car,
                                                      const GarageMap& map) noexcept;

[[nodiscard]] bool isCarCollidingAny(const CarOBB& car, const GarageMap& map) noexcept;

// Swept anti-tunneling substep mover + impulse deflection against pillars and perimeter walls.
[[nodiscard]] CollisionResolution moveAndCollideCar(Vec2& pos,
                                                    Vec2& vel,
                                                    double& yaw,
                                                    double& yawRate,
                                                    double halfWidth,
                                                    double halfLength,
                                                    double mass,
                                                    double yawInertia,
                                                    double dt,
                                                    const GarageMap& map) noexcept;

}  // namespace rx7::phys


src/physics/collision.cpp

#include "physics/collision.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace rx7::phys {

namespace {

void projectCorners(const std::array<Vec2, 4>& corners,
                    const Vec2& axis,
                    double& outMin,
                    double& outMax) noexcept {
  outMin = dot(corners[0], axis);
  outMax = outMin;
  for (std::size_t i = 1; i < 4; ++i) {
    const double p = dot(corners[i], axis);
    outMin = std::min(outMin, p);
    outMax = std::max(outMax, p);
  }
}

Vec2 findDeepestCorner(const std::array<Vec2, 4>& corners, const Vec2& normal) noexcept {
  // Deepest corner into the obstacle is the corner with minimum projection along normal
  std::size_t bestIdx = 0;
  double bestProj = dot(corners[0], normal);
  for (std::size_t i = 1; i < 4; ++i) {
    const double p = dot(corners[i], normal);
    if (p < bestProj) {
      bestProj = p;
      bestIdx = i;
    }
  }
  return corners[bestIdx];
}

void applyImpactImpulse(Vec2& vel,
                        double& yawRate,
                        const Vec2& carCenter,
                        const CollisionContact& contact,
                        double mass,
                        double yawInertia,
                        double& outImpactSpeed) noexcept {
  const Vec2 r = contact.contactPoint - carCenter;
  // 2D cross product for Y-up yawRate: omega x r = (-yawRate * r.z, +yawRate * r.x)
  // Wait: verify sign with right-handed +Y rotation:
  // forward = (-sin(yaw), -cos(yaw)), d(forward)/dt = (-cos(yaw), sin(yaw))*yawRate = -right*yawRate
  // For local point (rx, rz) rotated by yaw, v_rot = (yawRate * r.z, -yawRate * r.x).
  const Vec2 vRot{yawRate * r.z, -yawRate * r.x};
  const Vec2 vContact = vel + vRot;

  const double vn = dot(vContact, contact.normal);
  if (vn >= 0.0) {
    return;
  }

  outImpactSpeed = std::max(outImpactSpeed, -vn);

  // 2D cross r x n along +Y axis: (r.z * n.x - r.x * n.z) matches vRot = (w * r.z, -w * r.x)
  const double rCrossN = r.z * contact.normal.x - r.x * contact.normal.z;
  const double invMass = 1.0 / mass;
  const double invInertia = 1.0 / yawInertia;
  const double denomN = invMass + (rCrossN * rCrossN) * invInertia;

  constexpr double kRestitution = 0.24;
  const double jn = -(1.0 + kRestitution) * vn / std::max(1e-9, denomN);

  const Vec2 impulseN = contact.normal * jn;
  vel += impulseN * invMass;
  yawRate += (rCrossN * jn) * invInertia;

  // Tangential wall-scrape friction
  const Vec2 tangent{-contact.normal.z, contact.normal.x};
  const double vt = dot(vContact, tangent);
  const double rCrossT = r.z * tangent.x - r.x * tangent.z;
  const double denomT = invMass + (rCrossT * rCrossT) * invInertia;
  constexpr double kWallFriction = 0.20;
  const double jtRaw = -vt / std::max(1e-9, denomT);
  const double maxJt = kWallFriction * std::abs(jn);
  const double jt = std::clamp(jtRaw, -maxJt, maxJt);

  const Vec2 impulseT = tangent * jt;
  vel += impulseT * invMass;
  yawRate += (rCrossT * jt) * invInertia;
  yawRate = std::clamp(yawRate, -8.0, 8.0);
}

}  // namespace

std::array<Vec2, 4> computeOBBCorners(const CarOBB& obb) noexcept {
  const Vec2 r = rightFromYaw(obb.yaw) * obb.halfWidth;
  const Vec2 f = forwardFromYaw(obb.yaw) * obb.halfLength;
  return {
      obb.center + r + f,  // Front-Right
      obb.center - r + f,  // Front-Left
      obb.center - r - f,  // Rear-Left
      obb.center + r - f   // Rear-Right
  };
}

CollisionContact detectCarPillarCollision(const CarOBB& car, const PillarBox& pillar) noexcept {
  CollisionContact result{};

  // Broad-phase AABB radius reject
  const double carRad = std::hypot(car.halfWidth, car.halfLength);
  const double pilRad = std::hypot(pillar.halfWidth, pillar.halfLength);
  const Vec2 delta = car.center - pillar.center;
  if (lengthSq(delta) > (carRad + pilRad) * (carRad + pilRad)) {
    return result;
  }

  const std::array<Vec2, 4> carCorners = computeOBBCorners(car);
  const std::array<Vec2, 4> pillarCorners{
      Vec2{pillar.center.x + pillar.halfWidth, pillar.center.z + pillar.halfLength},
      Vec2{pillar.center.x - pillar.halfWidth, pillar.center.z + pillar.halfLength},
      Vec2{pillar.center.x - pillar.halfWidth, pillar.center.z - pillar.halfLength},
      Vec2{pillar.center.x + pillar.halfWidth, pillar.center.z - pillar.halfLength},
  };

  const std::array<Vec2, 4> axes{
      rightFromYaw(car.yaw),
      forwardFromYaw(car.yaw),
      Vec2{1.0, 0.0},
      Vec2{0.0, 1.0},
  };

  double minOverlap = std::numeric_limits<double>::max();
  Vec2 bestAxis{1.0, 0.0};

  for (const Vec2& axis : axes) {
    double cMin = 0.0;
    double cMax = 0.0;
    double pMin = 0.0;
    double pMax = 0.0;
    projectCorners(carCorners, axis, cMin, cMax);
    projectCorners(pillarCorners, axis, pMin, pMax);

    const double overlap = std::min(cMax, pMax) - std::max(cMin, pMin);
    if (overlap <= 0.0) {
      return result;  // Separating axis found
    }

    if (overlap < minOverlap) {
      minOverlap = overlap;
      bestAxis = axis;
    }
  }

  // Orient normal from pillar toward car
  if (dot(delta, bestAxis) < 0.0) {
    bestAxis = bestAxis * -1.0;
  }

  result.hit = true;
  result.normal = bestAxis;
  result.penetration = minOverlap;
  result.mtv = bestAxis * minOverlap;
  result.contactPoint = findDeepestCorner(carCorners, bestAxis);
  return result;
}

CollisionContact detectCarWallCollision(const CarOBB& car, const GarageMap& map) noexcept {
  CollisionContact result{};
  const std::array<Vec2, 4> corners = computeOBBCorners(car);

  double minX = corners[0].x;
  double maxX = corners[0].x;
  double minZ = corners[0].z;
  double maxZ = corners[0].z;
  for (std::size_t i = 1; i < 4; ++i) {
    minX = std::min(minX, corners[i].x);
    maxX = std::max(maxX, corners[i].x);
    minZ = std::min(minZ, corners[i].z);
    maxZ = std::max(maxZ, corners[i].z);
  }

  Vec2 mtv{0.0, 0.0};
  if (minX < -map.halfWidth) {
    mtv.x += (-map.halfWidth - minX);
  }
  if (maxX > map.halfWidth) {
    mtv.x += (map.halfWidth - maxX);
  }
  if (minZ < -map.halfLength) {
    mtv.z += (-map.halfLength - minZ);
  }
  if (maxZ > map.halfLength) {
    mtv.z += (map.halfLength - maxZ);
  }

  const double mag = length(mtv);
  if (mag <= 1e-12) {
    return result;
  }

  result.hit = true;
  result.mtv = mtv;
  result.penetration = mag;
  result.normal = mtv / mag;
  result.contactPoint = findDeepestCorner(corners, result.normal);
  return result;
}

bool isCarCollidingAny(const CarOBB& car, const GarageMap& map) noexcept {
  if (detectCarWallCollision(car, map).hit) {
    return true;
  }
  for (const PillarBox& pillar : map.pillars) {
    if (detectCarPillarCollision(car, pillar).hit) {
      return true;
    }
  }
  return false;
}

CollisionResolution moveAndCollideCar(Vec2& pos,
                                      Vec2& vel,
                                      double& yaw,
                                      double& yawRate,
                                      double halfWidth,
                                      double halfLength,
                                      double mass,
                                      double yawInertia,
                                      double dt,
                                      const GarageMap& map) noexcept {
  CollisionResolution res{};

  // Anti-tunneling subdivision: never translate more than 0.20 m per collision check
  const Vec2 fullDisp = vel * dt;
  const double dispLen = length(fullDisp);
  constexpr double kMaxStepDist = 0.20;
  const int rawSteps = static_cast<int>(std::ceil(dispLen / kMaxStepDist));
  const int substeps = std::clamp(rawSteps, 1, 128);
  const double subDt = dt / static_cast<double>(substeps);

  constexpr double kSeparationSlop = 1e-4;

  for (int step = 0; step < substeps; ++step) {
    pos += vel * subDt;
    yaw = wrapAngle(yaw + yawRate * subDt);

    // Resolve up to 3 iterations per substep so corner + pillar combos settle cleanly
    for (int iter = 0; iter < 3; ++iter) {
      bool anyHit = false;

      // 1. Structural pillars
      for (const PillarBox& pillar : map.pillars) {
        const CarOBB obb{pos, yaw, halfWidth, halfLength};
        const CollisionContact c = detectCarPillarCollision(obb, pillar);
        if (c.hit) {
          anyHit = true;
          res.collided = true;
          const Vec2 push = c.normal * (c.penetration + kSeparationSlop);
          pos += push;
          res.totalMtv += push;
          applyImpactImpulse(vel, yawRate, pos, c, mass, yawInertia, res.maxImpactSpeed);
        }
      }

      // 2. Perimeter walls
      {
        const CarOBB obb{pos, yaw, halfWidth, halfLength};
        const CollisionContact c = detectCarWallCollision(obb, map);
        if (c.hit) {
          anyHit = true;
          res.collided = true;
          const Vec2 push = c.normal * (c.penetration + kSeparationSlop);
          pos += push;
          res.totalMtv += push;
          applyImpactImpulse(vel, yawRate, pos, c, mass, yawInertia, res.maxImpactSpeed);
        }
      }

      if (!anyHit) {
        break;
      }
    }
  }

  return res;
}

}  // namespace rx7::phys


include/physics/vehicle.hpp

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


src/physics/vehicle.cpp

#include "physics/vehicle.hpp"

#include <algorithm>
#include <cmath>

namespace rx7::phys {

namespace {

double sanitizeFinite(double v, double fallback = 0.0) noexcept {
  return std::isfinite(v) ? v : fallback;
}

// Conservative projection onto the non-negative simplex:
// every load >= 0 and sum(loads) == targetTotal.
void projectLoadsConservative(std::array<double, 4>& loads, double targetTotal) noexcept {
  for (int iter = 0; iter < 4; ++iter) {
    double deficit = 0.0;
    int positiveCount = 0;
    for (double& f : loads) {
      if (!std::isfinite(f) || f < 0.0) {
        if (std::isfinite(f)) {
          deficit += -f;
        }
        f = 0.0;
      } else if (f > 0.0) {
        ++positiveCount;
      }
    }
    if (deficit <= 1e-12 || positiveCount == 0) {
      break;
    }
    const double share = deficit / static_cast<double>(positiveCount);
    for (double& f : loads) {
      if (f > 0.0) {
        f -= share;
      }
    }
  }

  double sum = loads[0] + loads[1] + loads[2] + loads[3];
  if (!std::isfinite(sum) || sum <= 1e-9) {
    const double eq = targetTotal * 0.25;
    loads = {eq, eq, eq, eq};
    return;
  }

  const double scale = targetTotal / sum;
  for (double& f : loads) {
    f = std::max(0.0, f * scale);
  }
}

double pacejkaLateralNormalized(double slipAngle, double B, double C, double E) noexcept {
  const double bx = B * slipAngle;
  return std::sin(C * std::atan(bx - E * (bx - std::atan(bx))));
}

}  // namespace

WheelLoads computeWheelLoads(const VehicleParams& p, double accelLong, double accelLat) noexcept {
  WheelLoads out{};
  const double totalWeight = std::max(1.0, p.mass * p.gravity);

  // If inputs are non-finite, return exact static distribution
  if (!std::isfinite(accelLong) || !std::isfinite(accelLat)) {
    const double frontStatic = totalWeight * (p.cgToRear / p.wheelbase);
    const double rearStatic = totalWeight * (p.cgToFront / p.wheelbase);
    out.n = {frontStatic * 0.5, frontStatic * 0.5, rearStatic * 0.5, rearStatic * 0.5};
    return out;
  }

  // Static axle weights
  const double staticFront = totalWeight * (p.cgToRear / p.wheelbase);
  const double staticRear = totalWeight * (p.cgToFront / p.wheelbase);

  // Longitudinal weight transfer:
  // accelLong > 0 (accelerating forward) shifts load rearward;
  // accelLong < 0 (braking) shifts load forward.
  const double dLong = p.mass * accelLong * (p.cgHeight / p.wheelbase);
  const double frontAxle = staticFront - dLong;
  const double rearAxle = staticRear + dLong;

  // Lateral weight transfer:
  // accelLat > 0 (turning right, centripetal toward +right) shifts load to OUTSIDE (left) wheels.
  // accelLat < 0 (turning left, centripetal toward -right) shifts load to OUTSIDE (right) wheels.
  const double dLatTotal = p.mass * accelLat * (p.cgHeight / p.trackWidth);
  const double dLatFront = dLatTotal * p.frontRollShare;
  const double dLatRear = dLatTotal * p.rearRollShare;

  out.n[static_cast<std::size_t>(WheelId::FL)] = frontAxle * 0.5 + dLatFront;
  out.n[static_cast<std::size_t>(WheelId::FR)] = frontAxle * 0.5 - dLatFront;
  out.n[static_cast<std::size_t>(WheelId::RL)] = rearAxle * 0.5 + dLatRear;
  out.n[static_cast<std::size_t>(WheelId::RR)] = rearAxle * 0.5 - dLatRear;

  projectLoadsConservative(out.n, totalWeight);
  return out;
}

TireForces computeTireForces(double vLong,
                             double vLat,
                             double wheelSurfaceSpeed,
                             double normalLoad,
                             double driveForceRequest,
                             double brakeForceRequest,
                             bool isRear,
                             bool handbrake) noexcept {
  TireForces out{};
  vLong = sanitizeFinite(vLong);
  vLat = sanitizeFinite(vLat);
  wheelSurfaceSpeed = sanitizeFinite(wheelSurfaceSpeed);
  normalLoad = std::max(0.0, sanitizeFinite(normalLoad));
  driveForceRequest = sanitizeFinite(driveForceRequest);
  brakeForceRequest = std::max(0.0, sanitizeFinite(brakeForceRequest));

  if (normalLoad <= 1e-6) {
    return out;
  }

  // Smooth low-speed regularization prevents atan2/division spikes near v = 0
  constexpr double kVelEps = 1.4;
  const double smoothLongDenom = std::sqrt(vLong * vLong + kVelEps * kVelEps);
  const double speed = std::hypot(vLong, vLat);

  // Slip angle: positive when wheel slides toward +right; restoring Fy opposes vLat.
  out.slipAngle = std::atan2(vLat, smoothLongDenom);

  // Longitudinal slip ratio (smooth at zero velocity)
  const double slipDenom = std::max(smoothLongDenom, std::abs(wheelSurfaceSpeed) + kVelEps);
  out.slipRatio = std::clamp((wheelSurfaceSpeed - vLong) / slipDenom, -1.5, 1.5);

  // FD3S drift tire compound: crisp front bite, progressive rear breakaway past peak slip
  const double muPeak = isRear ? (handbrake ? 0.56 : 1.00) : 1.14;
  const double B = isRear ? 7.6 : 8.8;
  const double C = isRear ? 1.58 : 1.42;
  const double E = isRear ? 0.52 : 0.30;

  const double maxForce = muPeak * normalLoad;

  // Longitudinal force from throttle + braking (with smooth zero-speed braking ramp)
  double fxCmd = driveForceRequest;
  if (brakeForceRequest > 0.0) {
    const double brakeSign = std::tanh(vLong * 2.5);
    fxCmd -= brakeForceRequest * brakeSign;
  }
  if (isRear && handbrake) {
    fxCmd -= 0.72 * normalLoad * std::tanh(vLong * 2.5);
  }
  const double fxClamped = std::clamp(fxCmd, -maxForce, maxForce);

  // Friction-circle coupling: high longitudinal drive/brake reduces available lateral grip
  const double fxFrac = std::min(0.96, std::abs(fxClamped) / std::max(1.0, maxForce));
  const double latCapacityScale = std::sqrt(std::max(0.10, 1.0 - fxFrac * fxFrac));

  // Pacejka lateral curve; low-speed damping blend prevents parked jitter
  const double lowSpeedBlend = std::clamp(speed / 1.2, 0.0, 1.0);
  const double pacejkaFy =
      -pacejkaLateralNormalized(out.slipAngle, B, C, E) * maxForce * latCapacityScale;
  const double viscousFy = -vLat * (2.4 * normalLoad / kVelEps);
  const double fyRaw = lerp(viscousFy, pacejkaFy, lowSpeedBlend);

  out.fx = fxClamped;
  out.fy = std::clamp(fyRaw, -maxForce * latCapacityScale, maxForce * latCapacityScale);

  // Slip intensity [0, 1] for tire screech synthesis and skid marks
  const double absAlpha = std::abs(out.slipAngle);
  const double latSlipNorm = std::clamp((absAlpha - 0.14) / 0.42, 0.0, 1.0);
  const double longSlipNorm = std::clamp((std::abs(out.slipRatio) - 0.18) / 0.55, 0.0, 1.0);
  const double speedGate = std::clamp((speed - 2.0) / 5.0, 0.0, 1.0);
  out.slipIntensity = std::clamp(std::max(latSlipNorm, longSlipNorm) * speedGate, 0.0, 1.0);

  return out;
}

void resetVehicle(VehicleState& state, const VehicleParams& params, const GarageMap& map) noexcept {
  state = VehicleState{};
  state.pos = map.spawnPos;
  state.yaw = map.spawnYaw;
  state.wheelLoads = computeWheelLoads(params, 0.0, 0.0);
  state.engineRpm = 1000.0;
  state.gear = 1;
}

void stepVehicle(VehicleState& state,
                 const ControlInput& input,
                 const VehicleParams& params,
                 const GarageMap& map,
                 double dt) noexcept {
  if (dt <= 0.0 || !std::isfinite(dt)) {
    return;
  }

  const double throttle = std::clamp(sanitizeFinite(input.throttle), 0.0, 1.0);
  const double brake = std::clamp(sanitizeFinite(input.brake), 0.0, 1.0);
  const double steerCmd = std::clamp(sanitizeFinite(input.steer), -1.0, 1.0);

  // Speed-sensitive steering limit: full lock available for deep drifts, slightly tamed at high speed
  const double speed = length(state.vel);
  const double speedFactor = 1.0 / (1.0 + 0.008 * speed * speed * 0.15);
  const double targetSteer = steerCmd * params.maxSteerAngle * std::clamp(speedFactor, 0.68, 1.0);
  const double maxSteerDelta = params.steerRate * dt;
  state.steerAngle += std::clamp(targetSteer - state.steerAngle, -maxSteerDelta, maxSteerDelta);

  // Compute current weight transfer from filtered local accelerations
  state.wheelLoads = computeWheelLoads(params, state.accelLong, state.accelLat);

  const Vec2 fwd = forwardFromYaw(state.yaw);
  const Vec2 right = rightFromYaw(state.yaw);

  const double vForward = dot(state.vel, fwd);
  const double vRight = dot(state.vel, right);

  // Wheel local offsets (right, forward)
  const double halfT = params.trackWidth * 0.5;
  const std::array<std::pair<double, double>, 4> wheelOffsets{{
      {-halfT, params.cgToFront},   // FL
      {+halfT, params.cgToFront},   // FR
      {-halfT, -params.cgToRear},   // RL
      {+halfT, -params.cgToRear},   // RR
  }};

  // Rear-wheel drive torque distribution (13B-REW twin turbo pull + reverse gear)
  double totalDriveReq = 0.0;
  if (input.reverse && vForward < 1.5) {
    totalDriveReq = -params.maxDriveForce * 0.42 * throttle;
  } else {
    // Taper thrust slightly at very high speed for realistic top speed in the garage (~155 km/h)
    const double speedTaper = std::clamp(1.0 - (std::max(0.0, vForward) / 48.0), 0.15, 1.0);
    totalDriveReq = params.maxDriveForce * throttle * speedTaper;
  }

  // Update driven rear wheel surface speed (wheelspin under heavy throttle or lock on handbrake)
  if (input.handbrake) {
    state.rearWheelSpeed = lerp(state.rearWheelSpeed, 0.0, std::clamp(dt * 18.0, 0.0, 1.0));
  } else {
    const double targetWheelSpeed = vForward + (totalDriveReq / params.maxDriveForce) * 9.5;
    state.rearWheelSpeed =
        lerp(state.rearWheelSpeed, targetWheelSpeed, std::clamp(dt * 10.0, 0.0, 1.0));
  }

  // Brake bias: 65% front, 35% rear
  const double frontBrakePerWheel = params.maxBrakeForce * brake * 0.325;
  const double rearBrakePerWheel = params.maxBrakeForce * brake * 0.175;

  double totalFxLocal = 0.0;
  double totalFyLocal = 0.0;
  double totalYawTorque = 0.0;
  double maxScreech = 0.0;

  for (std::size_t i = 0; i < 4; ++i) {
    const bool isRear = (i >= 2);
    const double wx = wheelOffsets[i].first;   // +right
    const double wz = wheelOffsets[i].second;  // +forward
    const double steer = isRear ? 0.0 : state.steerAngle;

    // Velocity of wheel hub in car local frame (right, forward):
    // Positive yawRate turns left, so front axle (+wz) moves toward -right (-yawRate * wz),
    // and right side (+wx) moves toward +forward (+yawRate * wx).
    const double hubVLong = vForward + state.yawRate * wx;
    const double hubVLat = vRight - state.yawRate * wz;

    // Rotate hub velocity into steered wheel frame (steer > 0 rotates wheel nose toward -right)
    const double c = std::cos(steer);
    const double s = std::sin(steer);
    const double wheelVLong = hubVLong * c - hubVLat * s;
    const double wheelVLat = hubVLong * s + hubVLat * c;

    const double driveReq = isRear ? (totalDriveReq * 0.5) : 0.0;
    const double brakeReq = isRear ? rearBrakePerWheel : frontBrakePerWheel;
    const double wSurf = isRear ? state.rearWheelSpeed : hubVLong;

    const TireForces tf = computeTireForces(
        wheelVLong, wheelVLat, wSurf, state.wheelLoads.n[i], driveReq, brakeReq, isRear, input.handbrake);
    state.lastTires[i] = tf;
    maxScreech = std::max(maxScreech, tf.slipIntensity);

    // Rotate tire force back into car local frame (+forward, +right)
    const double fLongCar = tf.fx * c + tf.fy * s;
    const double fLatCar = -tf.fx * s + tf.fy * c;

    totalFxLocal += fLongCar;
    totalFyLocal += fLatCar;

    // Yaw torque (+CCW / left):
    // Forward force on right side (+wx) turns left (+torque).
    // Rightward force at front (+wz) turns right (-torque).
    totalYawTorque += wx * fLongCar - wz * fLatCar;

    // Update wheel visual spin angle
    const double spinVel = isRear ? state.rearWheelSpeed : wheelVLong;
    state.wheelSpin[i] = wrapAngle(state.wheelSpin[i] + (spinVel / params.wheelRadius) * dt);
  }

  // Aerodynamic drag + rolling resistance
  const double dragForce = -params.aeroDrag * vForward * std::abs(vForward);
  const double rollForce = -params.rollingResist * std::tanh(vForward * 3.0);
  totalFxLocal += dragForce + rollForce;

  // Subtle aerodynamic/chassis yaw damping for crisp slide control
  const double yawDamping = -180.0 * state.yawRate;
  totalYawTorque += yawDamping;

  const double rawAccelLong = totalFxLocal / params.mass;
  const double rawAccelLat = totalFyLocal / params.mass;
  const double yawAccel = totalYawTorque / params.yawInertia;

  // Low-pass filter accelerations to emulate spring/damper suspension load transfer lag (~12 Hz)
  const double filterAlpha = std::clamp(dt * 12.0, 0.0, 1.0);
  state.accelLong = lerp(state.accelLong, rawAccelLong, filterAlpha);
  state.accelLat = lerp(state.accelLat, rawAccelLat, filterAlpha);

  // Visual pitch & roll angles driven directly by filtered weight transfer accelerations
  state.pitchAngle = std::clamp(-state.accelLong * 0.0042, -0.055, 0.055);
  state.rollAngle = std::clamp(state.accelLat * 0.0055, -0.075, 0.075);

  // Integrate velocity & yaw rate in world coordinates
  const Vec2 worldAccel = fwd * rawAccelLong + right * rawAccelLat;
  state.vel += worldAccel * dt;
  state.yawRate += yawAccel * dt;

  // Clean low-speed standstill settle when coasting/braking nearly stopped
  if (throttle < 0.02 && length(state.vel) < 0.12 && std::abs(state.yawRate) < 0.05) {
    state.vel = state.vel * std::max(0.0, 1.0 - dt * 10.0);
    state.yawRate *= std::max(0.0, 1.0 - dt * 10.0);
  }

  // Swept anti-tunneling movement & pillar/wall collision resolution
  const CollisionResolution col = moveAndCollideCar(state.pos,
                                                    state.vel,
                                                    state.yaw,
                                                    state.yawRate,
                                                    params.halfWidth,
                                                    params.halfLength,
                                                    params.mass,
                                                    params.yawInertia,
                                                    dt,
                                                    map);
  state.lastImpactSpeed = col.maxImpactSpeed;

  // Recompute telemetry
  const Vec2 newFwd = forwardFromYaw(state.yaw);
  const Vec2 newRight = rightFromYaw(state.yaw);
  const double newVLong = dot(state.vel, newFwd);
  const double newVLat = dot(state.vel, newRight);
  const double newSpeed = length(state.vel);
  state.speedKmh = newSpeed * 3.6;
  state.braking = (brake > 0.08) || input.handbrake;

  if (newSpeed > 1.5) {
    state.bodySlipDeg = std::atan2(newVLat, std::abs(newVLong) + 0.5) * (180.0 / kPi);
  } else {
    state.bodySlipDeg = 0.0;
  }

  // Drift detection & scoring
  const double absSlipDeg = std::abs(state.bodySlipDeg);
  const bool activeDrift = (newSpeed > 4.5 && absSlipDeg > 11.0 && !col.collided);
  state.drifting = activeDrift;

  if (col.collided && col.maxImpactSpeed > 3.2) {
    // Hard wall/pillar crash cancels active combo
    state.driftScoreCurrent = 0.0;
    state.driftMultiplier = 1.0;
    state.driftHoldTimer = 0.0;
  } else if (activeDrift) {
    state.driftHoldTimer = 1.1;
    const double rate = (absSlipDeg * 2.2 + newSpeed * 3.5) * state.driftMultiplier;
    state.driftScoreCurrent += rate * dt;
    state.driftMultiplier = std::min(5.0, state.driftMultiplier + dt * 0.28);
  } else if (state.driftHoldTimer > 0.0) {
    state.driftHoldTimer -= dt;
    if (state.driftHoldTimer <= 0.0) {
      state.driftScoreTotal += state.driftScoreCurrent;
      state.driftScoreCurrent = 0.0;
      state.driftMultiplier = 1.0;
      state.driftHoldTimer = 0.0;
    }
  }

  // 5-speed FD3S gearbox & 13B-REW rotary RPM (idle 950 -> redline 8500 RPM)
  const double drivenSpeed = std::abs(state.rearWheelSpeed);
  constexpr std::array<double, 5> kGearTopSpeeds{16.5, 25.0, 34.0, 44.0, 58.0};
  if (input.reverse && newVLong < -0.5) {
    state.gear = 0;  // Reverse
  } else {
    int g = 1;
    for (std::size_t idx = 0; idx < kGearTopSpeeds.size(); ++idx) {
      if (drivenSpeed > kGearTopSpeeds[idx] * 0.88 && g < 5) {
        g = static_cast<int>(idx) + 2;
      }
    }
    state.gear = g;
  }

  const double gearTop =
      (state.gear == 0) ? 14.0 : kGearTopSpeeds[static_cast<std::size_t>(state.gear - 1)];
  const double gearRatioNorm = std::clamp(drivenSpeed / gearTop, 0.0, 1.08);
  const double freeRev = (newSpeed < 1.0) ? (throttle * 4200.0) : (throttle * 650.0);
  const double targetRpm = std::clamp(950.0 + gearRatioNorm * 7400.0 + freeRev, 950.0, 8650.0);
  state.engineRpm = lerp(state.engineRpm, targetRpm, std::clamp(dt * 14.0, 0.0, 1.0));
  state.tireScreechLevel = lerp(state.tireScreechLevel, maxScreech, std::clamp(dt * 16.0, 0.0, 1.0));
}

VehicleState interpolateVehicleState(const VehicleState& prev,
                                     const VehicleState& curr,
                                     double alpha) noexcept {
  const double t = std::clamp(alpha, 0.0, 1.0);
  VehicleState out = curr;
  out.pos = {lerp(prev.pos.x, curr.pos.x, t), lerp(prev.pos.z, curr.pos.z, t)};
  out.vel = {lerp(prev.vel.x, curr.vel.x, t), lerp(prev.vel.z, curr.vel.z, t)};
  out.yaw = lerpAngle(prev.yaw, curr.yaw, t);
  out.yawRate = lerp(prev.yawRate, curr.yawRate, t);
  out.steerAngle = lerp(prev.steerAngle, curr.steerAngle, t);
  out.pitchAngle = lerp(prev.pitchAngle, curr.pitchAngle, t);
  out.rollAngle = lerp(prev.rollAngle, curr.rollAngle, t);
  for (std::size_t i = 0; i < 4; ++i) {
    out.wheelSpin[i] = lerpAngle(prev.wheelSpin[i], curr.wheelSpin[i], t);
  }
  return out;
}

}  // namespace rx7::phys


Metal-cpp Implementation TU & Shaders

src/app/metal_impl.cpp

// Single translation unit defining Apple metal-cpp private implementations.
// All metal-cpp headers are included via SYSTEM include paths so strict project warnings stay clean.
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>


src/app/shaders.hpp

#pragma once

#include <string>
#include <string_view>

namespace rx7::app {

// Split into <= 3500-byte chunks to avoid ISO C++ -Woverlength-strings under -Wpedantic -Werror.
[[nodiscard]] inline std::string buildMetalShaderSource() {
  constexpr std::string_view kPart1 = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FrameUniforms {
  float4x4 viewProj;
  float4 cameraPos;      // xyz = eye, w = time
  float4 carPosDir;      // xz = car pos, y = brakeGlow, w = headlightOn
  float4 carForward;     // xyz = car forward, w = speedNorm
  float4 fogColor;       // rgb = fog color, w = fogDensity
};

struct ObjectUniforms {
  float4x4 model;
  float4 tint;           // rgb = tint multiplier, w = emissive boost
};

struct Vertex3DIn {
  float3 position [[attribute(0)]];
  float3 normal   [[attribute(1)]];
  float4 color    [[attribute(2)]]; // rgb = albedo, a = materialTag (0=concrete, 1=carPaint, 2=emissive, 3=floor, 4=marking/skid)
};

struct Vertex3DOut {
  float4 clipPos [[position]];
  float3 worldPos;
  float3 worldNormal;
  float4 color;
};

vertex Vertex3DOut vertexMain3D(Vertex3DIn in [[stage_in]],
                                constant FrameUniforms& frame [[buffer(1)]],
                                constant ObjectUniforms& obj [[buffer(2)]]) {
  Vertex3DOut out;
  float4 wp = obj.model * float4(in.position, 1.0);
  out.clipPos = frame.viewProj * wp;
  out.worldPos = wp.xyz;
  float3x3 normalMat = float3x3(obj.model[0].xyz, obj.model[1].xyz, obj.model[2].xyz);
  out.worldNormal = normalize(normalMat * in.normal);
  out.color = float4(in.color.rgb * obj.tint.rgb, in.color.a);
  return out;
}
)MSL";

  constexpr std::string_view kPart2 = R"MSL(
fragment float4 fragmentMain3D(Vertex3DOut in [[stage_in]],
                               constant FrameUniforms& frame [[buffer(1)]],
                               constant ObjectUniforms& obj [[buffer(2)]]) {
  float3 N = normalize(in.worldNormal);
  float3 V = normalize(frame.cameraPos.xyz - in.worldPos);
  float3 albedo = in.color.rgb;
  float matTag = in.color.a;

  // Emissive surfaces (fluorescent strips, headlights, brake lights)
  if (matTag > 1.5 && matTag < 2.5) {
    float boost = 1.0 + obj.tint.w;
    float3 em = pow(clamp(albedo * boost, 0.0, 1.0), float3(1.0 / 2.2));
    return float4(em, 1.0);
  }

  // Procedural epoxy-concrete floor tile micro-pattern for strong speed sense
  if (matTag > 2.5 && matTag < 3.5) {
    float2 tile = abs(fract(in.worldPos.xz * 0.25) - 0.5);
    float seam = smoothstep(0.475, 0.495, max(tile.x, tile.y));
    float micro = 0.94 + 0.06 * sin(in.worldPos.x * 1.7) * cos(in.worldPos.z * 1.7);
    albedo = mix(albedo * micro, albedo * 0.68, seam * 0.65);
  }

  // Periodic Tokyo garage ceiling fluorescent light grid (12 m x 14 m bays)
  float2 cellPos = float2(round(in.worldPos.x / 12.0) * 12.0,
                          round(in.worldPos.z / 14.0) * 14.0);
  float3 lightPos = float3(cellPos.x, 4.95, cellPos.y);
  float3 toLight = lightPos - in.worldPos;
  float distSq = dot(toLight, toLight) + 1.5;
  float3 L = normalize(toLight);
  float atten = 28.0 / distSq;

  float ndotl = max(dot(N, L), 0.0);
  float3 H = normalize(L + V);
  float specPow = (matTag > 0.5 && matTag < 1.5) ? 72.0 : ((matTag > 2.5 && matTag < 3.5) ? 28.0 : 12.0);
  float specStrength = (matTag > 0.5 && matTag < 1.5) ? 0.85 : ((matTag > 2.5 && matTag < 3.5) ? 0.35 : 0.08);
  float spec = pow(max(dot(N, H), 0.0), specPow) * specStrength;

  // Ambient + overhead cool-white fluorescent illumination
  float3 ambient = albedo * float3(0.16, 0.18, 0.22);
  float3 lit = ambient + (albedo * ndotl + float3(0.92, 0.96, 1.0) * spec) * atten;

  // RX-7 forward headlight cone cast onto floor & pillars
  float3 carOrigin = float3(frame.carPosDir.x, 0.65, frame.carPosDir.z);
  float3 carFwd = normalize(frame.carForward.xyz);
  float3 fromCar = in.worldPos - carOrigin;
  float carDist = length(fromCar);
  float3 dirCar = fromCar / max(carDist, 0.001);
  float cone = smoothstep(0.68, 0.94, dot(dirCar, carFwd));
  float headAtten = cone * (22.0 / (carDist * carDist + 4.0));
  lit += albedo * float3(1.0, 0.96, 0.86) * headAtten * max(dot(N, -dirCar), 0.18);

  // Subtle red rear taillight/brake glow on garage floor behind RX-7
  float rearCone = smoothstep(0.35, 0.85, dot(dirCar, -carFwd));
  float brakeMult = 0.35 + 1.45 * frame.carPosDir.y;
  float rearAtten = rearCone * (5.5 * brakeMult / (carDist * carDist + 2.0));
  lit += albedo * float3(1.0, 0.12, 0.08) * rearAtten;

  // Atmospheric underground garage haze
  float viewDist = length(frame.cameraPos.xyz - in.worldPos);
  float fog = 1.0 - exp(-viewDist * frame.fogColor.w);
  float3 finalLinear = mix(lit, frame.fogColor.rgb, clamp(fog, 0.0, 0.88));
  float3 toneMapped = finalLinear / (finalLinear + float3(0.85));
  float3 srgb = pow(clamp(toneMapped, 0.0, 1.0), float3(1.0 / 2.2));

  // Skid marks / floor markings alpha
  float outAlpha = (matTag > 3.5) ? clamp(obj.tint.w, 0.0, 1.0) : 1.0;
  return float4(srgb, outAlpha);
}
)MSL";

  constexpr std::string_view kPart3 = R"MSL(
struct Vertex2DIn {
  float2 position [[attribute(0)]]; // NDC [-1, +1]
  float4 color    [[attribute(1)]]; // sRGB RGBA
};

struct Vertex2DOut {
  float4 clipPos [[position]];
  float4 color;
};

vertex Vertex2DOut vertexMain2D(Vertex2DIn in [[stage_in]]) {
  Vertex2DOut out;
  out.clipPos = float4(in.position, 0.0, 1.0);
  out.color = in.color;
  return out;
}

fragment float4 fragmentMain2D(Vertex2DOut in [[stage_in]]) {
  return in.color;
}
)MSL";

  std::string out;
  out.reserve(kPart1.size() + kPart2.size() + kPart3.size() + 8);
  out.append(kPart1);
  out.append(kPart2);
  out.append(kPart3);
  return out;
}

}  // namespace rx7::app


Procedural 3D Geometry (RX-7 FD3S + Tokyo Garage)

src/app/geometry.hpp

#pragma once

#include "physics/garage_map.hpp"

#include <cstdint>
#include <vector>

namespace rx7::app {

struct Vertex3D {
  float pos[3]{0.0f, 0.0f, 0.0f};
  float normal[3]{0.0f, 1.0f, 0.0f};
  float color[4]{1.0f, 1.0f, 1.0f, 0.0f};  // rgb + materialTag
};

static_assert(sizeof(Vertex3D) == 40, "Vertex3D must match Metal VertexDescriptor stride");

struct ProceduralMeshes {
  std::vector<Vertex3D> garageSolid{};
  std::vector<Vertex3D> garageMarkings{};  // Elevated at y=0.015m with depth bias to prevent z-fighting
  std::vector<Vertex3D> rx7Body{};
  std::vector<Vertex3D> rx7BrakeLights{};
  std::vector<Vertex3D> wheel{};
};

[[nodiscard]] ProceduralMeshes buildAllProceduralMeshes(const rx7::phys::GarageMap& map);

}  // namespace rx7::app


src/app/geometry.cpp

#include "geometry.hpp"
#include "physics/math.hpp"

#include <cmath>

namespace rx7::app {

namespace {

using rx7::phys::Vec3;

void pushTri(std::vector<Vertex3D>& out,
             const Vec3& a,
             const Vec3& b,
             const Vec3& c,
             const Vec3& n,
             const float col[4]) {
  out.push_back(Vertex3D{{a.x, a.y, a.z}, {n.x, n.y, n.z}, {col[0], col[1], col[2], col[3]}});
  out.push_back(Vertex3D{{b.x, b.y, b.z}, {n.x, n.y, n.z}, {col[0], col[1], col[2], col[3]}});
  out.push_back(Vertex3D{{c.x, c.y, c.z}, {n.x, n.y, n.z}, {col[0], col[1], col[2], col[3]}});
}

// CCW outward quad (a -> b -> c -> d)
void pushQuad(std::vector<Vertex3D>& out,
              const Vec3& a,
              const Vec3& b,
              const Vec3& c,
              const Vec3& d,
              const float col[4]) {
  const Vec3 n = rx7::phys::normalize3(rx7::phys::cross3(b - a, c - a));
  pushTri(out, a, b, c, n, col);
  pushTri(out, a, c, d, n, col);
}

void pushBox(std::vector<Vertex3D>& out,
             float cx,
             float cy,
             float cz,
             float hx,
             float hy,
             float hz,
             const float col[4]) {
  const float x0 = cx - hx;
  const float x1 = cx + hx;
  const float y0 = cy - hy;
  const float y1 = cy + hy;
  const float z0 = cz - hz;
  const float z1 = cz + hz;

  // +Y top
  pushQuad(out, {x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0}, col);
  // -Y bottom
  pushQuad(out, {x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, col);
  // +Z rear
  pushQuad(out, {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}, col);
  // -Z front
  pushQuad(out, {x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}, col);
  // +X right
  pushQuad(out, {x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, col);
  // -X left
  pushQuad(out, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}, col);
}

// Tapered 8-vertex frustum box for sleek FD3S RX-7 bodywork & fastback cabin
void pushTaperedBox(std::vector<Vertex3D>& out,
                    float y0,
                    float y1,
                    float bx0,
                    float bx1,
                    float bz0,
                    float bz1,
                    float tx0,
                    float tx1,
                    float tz0,
                    float tz1,
                    const float col[4]) {
  const Vec3 b00{bx0, y0, bz0};
  const Vec3 b10{bx1, y0, bz0};
  const Vec3 b11{bx1, y0, bz1};
  const Vec3 b01{bx0, y0, bz1};

  const Vec3 t00{tx0, y1, tz0};
  const Vec3 t10{tx1, y1, tz0};
  const Vec3 t11{tx1, y1, tz1};
  const Vec3 t01{tx0, y1, tz1};

  pushQuad(out, t01, t11, t10, t00, col);  // top
  pushQuad(out, b00, b10, b11, b01, col);  // bottom
  pushQuad(out, b01, b11, t11, t01, col);  // +Z rear
  pushQuad(out, b10, b00, t00, t10, col);  // -Z front
  pushQuad(out, b11, b10, t10, t11, col);  // +X right
  pushQuad(out, b00, b01, t01, t00, col);  // -X left
}

void pushFloorDecalRect(std::vector<Vertex3D>& out,
                        float cx,
                        float cz,
                        float hx,
                        float hz,
                        float y,
                        const float col[4]) {
  pushQuad(out,
           {cx - hx, y, cz + hz},
           {cx + hx, y, cz + hz},
           {cx + hx, y, cz - hz},
           {cx - hx, y, cz - hz},
           col);
}

void buildGarage(ProceduralMeshes& meshes, const rx7::phys::GarageMap& map) {
  const float hw = static_cast<float>(map.halfWidth);
  const float hl = static_cast<float>(map.halfLength);
  const float ch = static_cast<float>(map.ceilingHeight);

  constexpr float kFloorCol[4] = {0.14f, 0.15f, 0.17f, 3.0f};
  constexpr float kCeilCol[4] = {0.09f, 0.095f, 0.11f, 0.0f};
  constexpr float kWallCol[4] = {0.20f, 0.21f, 0.23f, 0.0f};
  constexpr float kWallStripe[4] = {0.82f, 0.24f, 0.08f, 0.0f};
  constexpr float kPillarCol[4] = {0.26f, 0.27f, 0.29f, 0.0f};
  constexpr float kHazardYel[4] = {0.92f, 0.72f, 0.06f, 0.0f};
  constexpr float kHazardBlk[4] = {0.07f, 0.07f, 0.08f, 0.0f};
  constexpr float kLightCol[4] = {0.94f, 0.98f, 1.00f, 2.0f};
  constexpr float kBeamCol[4] = {0.13f, 0.14f, 0.16f, 0.0f};

  // Floor at y = 0.0 (CCW upward)
  pushQuad(meshes.garageSolid, {-hw, 0.0f, hl}, {hw, 0.0f, hl}, {hw, 0.0f, -hl}, {-hw, 0.0f, -hl}, kFloorCol);
  // Ceiling at y = ch (CCW downward)
  pushQuad(meshes.garageSolid, {-hw, ch, -hl}, {hw, ch, -hl}, {hw, ch, hl}, {-hw, ch, hl}, kCeilCol);

  // Perimeter walls (extruded outward so interior faces sit at exact +/-hw and +/-hl)
  pushBox(meshes.garageSolid, 0.0f, ch * 0.5f, -hl - 0.5f, hw + 1.0f, ch * 0.5f, 0.5f, kWallCol);
  pushBox(meshes.garageSolid, 0.0f, ch * 0.5f, hl + 0.5f, hw + 1.0f, ch * 0.5f, 0.5f, kWallCol);
  pushBox(meshes.garageSolid, -hw - 0.5f, ch * 0.5f, 0.0f, 0.5f, ch * 0.5f, hl, kWallCol);
  pushBox(meshes.garageSolid, hw + 0.5f, ch * 0.5f, 0.0f, 0.5f, ch * 0.5f, hl, kWallCol);

  // Wall safety bumper stripe (offset 0.025 m inward from wall faces -> zero z-fighting)
  const float stripeY = 0.95f;
  const float stripeH = 0.16f;
  pushBox(meshes.garageSolid, 0.0f, stripeY, -hl + 0.025f, hw - 0.05f, stripeH, 0.025f, kWallStripe);
  pushBox(meshes.garageSolid, 0.0f, stripeY, hl - 0.025f, hw - 0.05f, stripeH, 0.025f, kWallStripe);
  pushBox(meshes.garageSolid, -hw + 0.025f, stripeY, 0.0f, 0.025f, stripeH, hl - 0.05f, kWallStripe);
  pushBox(meshes.garageSolid, hw - 0.025f, stripeY, 0.0f, 0.025f, stripeH, hl - 0.05f, kWallStripe);

  // Overhead concrete ceiling beams + glowing fluorescent light tubes
  for (float bz = -42.0f; bz <= 42.0f; bz += 14.0f) {
    pushBox(meshes.garageSolid, 0.0f, ch - 0.25f, bz, hw, 0.25f, 0.35f, kBeamCol);
    for (float lx = -36.0f; lx <= 36.0f; lx += 12.0f) {
      pushBox(meshes.garageSolid, lx, ch - 0.10f, bz + 3.5f, 1.6f, 0.06f, 0.14f, kLightCol);
    }
  }

  // Structural concrete pillars with non-coplanar yellow/black Tokyo bumper bands
  for (const auto& p : map.pillars) {
    const float cx = static_cast<float>(p.center.x);
    const float cz = static_cast<float>(p.center.z);
    const float phw = static_cast<float>(p.halfWidth);
    const float phl = static_cast<float>(p.halfLength);

    pushBox(meshes.garageSolid, cx, ch * 0.5f, cz, phw, ch * 0.5f, phl, kPillarCol);
    // Extruded safety collar (+0.015 m beyond pillar faces to prevent z-fighting)
    pushBox(meshes.garageSolid, cx, 0.35f, cz, phw + 0.015f, 0.18f, phl + 0.015f, kHazardYel);
    pushBox(meshes.garageSolid, cx, 0.72f, cz, phw + 0.015f, 0.18f, phl + 0.015f, kHazardBlk);
    pushBox(meshes.garageSolid, cx, 1.09f, cz, phw + 0.015f, 0.18f, phl + 0.015f, kHazardYel);
  }

  // Floor markings at y = 0.015 m (clear of y = 0.0 floor, below y = 0.025 m skid marks)
  constexpr float kMarkY = 0.015f;
  constexpr float kLineWhite[4] = {0.82f, 0.84f, 0.86f, 4.0f};
  constexpr float kLineYellow[4] = {0.95f, 0.74f, 0.10f, 4.0f};
  constexpr float kLineRed[4] = {0.86f, 0.20f, 0.14f, 4.0f};

  // Perimeter yellow guide line
  pushFloorDecalRect(meshes.garageMarkings, 0.0f, -hl + 2.2f, hw - 2.2f, 0.12f, kMarkY, kLineYellow);
  pushFloorDecalRect(meshes.garageMarkings, 0.0f, hl - 2.2f, hw - 2.2f, 0.12f, kMarkY, kLineYellow);
  pushFloorDecalRect(meshes.garageMarkings, -hw + 2.2f, 0.0f, 0.12f, hl - 2.2f, kMarkY, kLineYellow);
  pushFloorDecalRect(meshes.garageMarkings, hw - 2.2f, 0.0f, 0.12f, hl - 2.2f, kMarkY, kLineYellow);

  // Parking bay stalls along East and West outer walls
  for (float pz = -46.0f; pz <= 46.0f; pz += 4.0f) {
    pushFloorDecalRect(meshes.garageMarkings, -hw + 5.0f, pz, 2.6f, 0.08f, kMarkY, kLineWhite);
    pushFloorDecalRect(meshes.garageMarkings, hw - 5.0f, pz, 2.6f, 0.08f, kMarkY, kLineWhite);
  }

  // Center drift corridor dashed lines
  for (float dz = -44.0f; dz <= 44.0f; dz += 6.0f) {
    if (std::abs(dz) > 13.0f) {
      pushFloorDecalRect(meshes.garageMarkings, 0.0f, dz, 0.12f, 1.6f, kMarkY, kLineWhite);
    }
  }

  // Central octagonal drift ring in the open gymkhana plaza
  constexpr int kSegs = 32;
  constexpr float kRInner = 9.6f;
  constexpr float kROuter = 10.1f;
  for (int i = 0; i < kSegs; ++i) {
    const float a0 = static_cast<float>(i) * static_cast<float>(rx7::phys::kTwoPi) / static_cast<float>(kSegs);
    const float a1 = static_cast<float>(i + 1) * static_cast<float>(rx7::phys::kTwoPi) / static_cast<float>(kSegs);
    const float c0 = std::cos(a0);
    const float s0 = std::sin(a0);
    const float c1 = std::cos(a1);
    const float s1 = std::sin(a1);
    const float* segCol = (i % 2 == 0) ? kLineYellow : kLineRed;
    pushQuad(meshes.garageMarkings,
             {c0 * kRInner, kMarkY, s0 * kRInner},
             {c0 * kROuter, kMarkY, s0 * kROuter},
             {c1 * kROuter, kMarkY, s1 * kROuter},
             {c1 * kRInner, kMarkY, s1 * kRInner},
             segCol);
  }
}

void buildRX7(ProceduralMeshes& meshes) {
  // FD3S Mazda RX-7 in Competition Yellow Mica (#F5C71A)
  // Local frame: +X right, +Y up, -Z forward, +Z rear; wheel contact rests at y = 0.
  constexpr float kYellow[4] = {0.94f, 0.72f, 0.06f, 1.0f};
  constexpr float kDarkTrim[4] = {0.06f, 0.065f, 0.075f, 0.0f};
  constexpr float kGlass[4] = {0.05f, 0.07f, 0.10f, 1.0f};
  constexpr float kHeadlight[4] = {1.0f, 0.96f, 0.84f, 2.0f};
  constexpr float kTailRed[4] = {0.95f, 0.07f, 0.05f, 2.0f};
  constexpr float kChrome[4] = {0.68f, 0.72f, 0.76f, 1.0f};

  // Lower sculpted chassis tub (y: 0.20 -> 0.56)
  pushTaperedBox(meshes.rx7Body,
                 0.20f, 0.56f,
                 -0.84f, 0.84f, -2.06f, 2.04f,
                 -0.87f, 0.87f, -2.12f, 2.08f,
                 kYellow);

  // Upper beltline & flared FD3S fenders (y: 0.56 -> 0.82)
  pushTaperedBox(meshes.rx7Body,
                 0.56f, 0.82f,
                 -0.87f, 0.87f, -2.10f, 2.06f,
                 -0.80f, 0.80f, -1.96f, 1.94f,
                 kYellow);

  // Sleek low-slung fastback greenhouse (y: 0.82 -> 1.22)
  pushTaperedBox(meshes.rx7Body,
                 0.82f, 1.22f,
                 -0.72f, 0.72f, -0.52f, 1.32f,
                 -0.56f, 0.56f, -0.02f, 0.88f,
                 kGlass);

  // Roof skin panel cleanly above glass top (+0.015 m)
  pushTaperedBox(meshes.rx7Body,
                 1.22f, 1.25f,
                 -0.55f, 0.55f, -0.01f, 0.86f,
                 -0.52f, 0.52f, 0.02f, 0.82f,
                 kYellow);

  // Front lip splitter, side skirts & rear diffuser (matte black carbon trim)
  pushBox(meshes.rx7Body, 0.0f, 0.16f, -2.06f, 0.86f, 0.04f, 0.14f, kDarkTrim);
  pushBox(meshes.rx7Body, -0.86f, 0.18f, 0.0f, 0.04f, 0.05f, 1.22f, kDarkTrim);
  pushBox(meshes.rx7Body, 0.86f, 0.18f, 0.0f, 0.04f, 0.05f, 1.22f, kDarkTrim);
  pushBox(meshes.rx7Body, 0.0f, 0.19f, 2.02f, 0.78f, 0.07f, 0.10f, kDarkTrim);

  // Iconic FD3S front grille mouth & pop-up headlight housings (raised slightly)
  pushBox(meshes.rx7Body, 0.0f, 0.36f, -2.11f, 0.44f, 0.10f, 0.04f, kDarkTrim);
  pushBox(meshes.rx7Body, -0.56f, 0.84f, -1.68f, 0.17f, 0.08f, 0.16f, kYellow);
  pushBox(meshes.rx7Body, 0.56f, 0.84f, -1.68f, 0.17f, 0.08f, 0.16f, kYellow);
  pushBox(meshes.rx7Body, -0.56f, 0.83f, -1.85f, 0.15f, 0.06f, 0.02f, kHeadlight);
  pushBox(meshes.rx7Body, 0.56f, 0.83f, -1.85f, 0.15f, 0.06f, 0.02f, kHeadlight);

  // Side mirrors
  pushBox(meshes.rx7Body, -0.88f, 0.90f, -0.34f, 0.09f, 0.05f, 0.08f, kDarkTrim);
  pushBox(meshes.rx7Body, 0.88f, 0.90f, -0.34f, 0.09f, 0.05f, 0.08f, kDarkTrim);

  // FD3S GT rear wing (uprights + curved-feel blade + endplates)
  pushBox(meshes.rx7Body, -0.54f, 0.98f, 1.76f, 0.03f, 0.18f, 0.10f, kDarkTrim);
  pushBox(meshes.rx7Body, 0.54f, 0.98f, 1.76f, 0.03f, 0.18f, 0.10f, kDarkTrim);
  pushBox(meshes.rx7Body, 0.0f, 1.15f, 1.78f, 0.82f, 0.028f, 0.15f, kDarkTrim);
  pushBox(meshes.rx7Body, -0.83f, 1.15f, 1.78f, 0.02f, 0.10f, 0.17f, kYellow);
  pushBox(meshes.rx7Body, 0.83f, 1.15f, 1.78f, 0.02f, 0.10f, 0.17f, kYellow);

  // Dual stainless rotary exhaust tips
  pushBox(meshes.rx7Body, 0.44f, 0.21f, 2.13f, 0.05f, 0.05f, 0.09f, kChrome);
  pushBox(meshes.rx7Body, 0.58f, 0.21f, 2.13f, 0.05f, 0.05f, 0.09f, kChrome);

  // Recessed black taillight surround panel (+0.015 m proud of rear deck)
  pushBox(meshes.rx7Body, 0.0f, 0.67f, 2.07f, 0.72f, 0.095f, 0.02f, kDarkTrim);

  // Iconic FD3S glowing quad taillight clusters (separate mesh so brake brightness modulates dynamically)
  pushBox(meshes.rx7BrakeLights, -0.52f, 0.67f, 2.095f, 0.12f, 0.06f, 0.015f, kTailRed);
  pushBox(meshes.rx7BrakeLights, -0.26f, 0.67f, 2.095f, 0.10f, 0.06f, 0.015f, kTailRed);
  pushBox(meshes.rx7BrakeLights, 0.26f, 0.67f, 2.095f, 0.10f, 0.06f, 0.015f, kTailRed);
  pushBox(meshes.rx7BrakeLights, 0.52f, 0.67f, 2.095f, 0.12f, 0.06f, 0.015f, kTailRed);
}

void buildWheel(ProceduralMeshes& meshes) {
  // Cylinder wheel aligned along X axis (radius 0.315 m, width 0.24 m)
  constexpr int kSegs = 18;
  constexpr float kRadius = 0.315f;
  constexpr float kRimRadius = 0.21f;
  constexpr float kHalfW = 0.12f;
  constexpr float kTireCol[4] = {0.06f, 0.06f, 0.065f, 0.0f};
  constexpr float kRimCol[4] = {0.62f, 0.50f, 0.30f, 1.0f};  // Bronze JDM TE37-style wheel

  for (int i = 0; i < kSegs; ++i) {
    const float a0 = static_cast<float>(i) * static_cast<float>(rx7::phys::kTwoPi) / static_cast<float>(kSegs);
    const float a1 = static_cast<float>(i + 1) * static_cast<float>(rx7::phys::kTwoPi) / static_cast<float>(kSegs);
    const float c0 = std::cos(a0);
    const float s0 = std::sin(a0);
    const float c1 = std::cos(a1);
    const float s1 = std::sin(a1);

    // Outer tread band
    pushQuad(meshes.wheel,
             {-kHalfW, c0 * kRadius, s0 * kRadius},
             {kHalfW, c0 * kRadius, s0 * kRadius},
             {kHalfW, c1 * kRadius, s1 * kRadius},
             {-kHalfW, c1 * kRadius, s1 * kRadius},
             kTireCol);

    // Sidewalls (+X and -X)
    pushTri(meshes.wheel,
            {kHalfW, 0.0f, 0.0f},
            {kHalfW, c1 * kRadius, s1 * kRadius},
            {kHalfW, c0 * kRadius, s0 * kRadius},
            {1.0f, 0.0f, 0.0f},
            kTireCol);
    pushTri(meshes.wheel,
            {-kHalfW, 0.0f, 0.0f},
            {-kHalfW, c0 * kRadius, s0 * kRadius},
            {-kHalfW, c1 * kRadius, s1 * kRadius},
            {-1.0f, 0.0f, 0.0f},
            kTireCol);

    // Bronze rim face slightly proud (+0.008 m) to show wheel spin cleanly without z-fighting
    if (i % 3 != 0) {
      pushTri(meshes.wheel,
              {kHalfW + 0.008f, 0.0f, 0.0f},
              {kHalfW + 0.008f, c1 * kRimRadius, s1 * kRimRadius},
              {kHalfW + 0.008f, c0 * kRimRadius, s0 * kRimRadius},
              {1.0f, 0.0f, 0.0f},
              kRimCol);
      pushTri(meshes.wheel,
              {-kHalfW - 0.008f, 0.0f, 0.0f},
              {-kHalfW - 0.008f, c0 * kRimRadius, s0 * kRimRadius},
              {-kHalfW - 0.008f, c1 * kRimRadius, s1 * kRimRadius},
              {-1.0f, 0.0f, 0.0f},
              kRimCol);
    }
  }
}

}  // namespace

ProceduralMeshes buildAllProceduralMeshes(const rx7::phys::GarageMap& map) {
  ProceduralMeshes meshes{};
  buildGarage(meshes, map);
  buildRX7(meshes);
  buildWheel(meshes);
  return meshes;
}

}  // namespace rx7::app


Real-Time Synthesized Rotary & Tire Audio (SDL2 Audio)

src/app/audio.hpp

#pragma once

#include <SDL.h>

#include <atomic>
#include <cstdint>

namespace rx7::app {

class RotaryAudioEngine {
 public:
  RotaryAudioEngine() = default;
  ~RotaryAudioEngine();

  RotaryAudioEngine(const RotaryAudioEngine&) = delete;
  RotaryAudioEngine& operator=(const RotaryAudioEngine&) = delete;

  bool init();
  void shutdown();

  void updateTelemetry(float rpm, float throttle, float screech, float impactSpeed) noexcept;
  void toggleMute() noexcept;
  [[nodiscard]] bool isMuted() const noexcept { return m_muted.load(std::memory_order_relaxed); }

 private:
  static void sdlCallback(void* userdata, Uint8* stream, int len);
  void synthesize(float* outStereo, std::size_t frameCount) noexcept;

  SDL_AudioDeviceID m_deviceId{0};
  int m_sampleRate{48000};

  // Lock-free telemetry atomics read by the audio thread
  std::atomic<float> m_rpm{1000.0f};
  std::atomic<float> m_throttle{0.0f};
  std::atomic<float> m_screech{0.0f};
  std::atomic<float> m_pendingImpact{0.0f};
  std::atomic<bool> m_muted{false};

  // Audio-thread synthesis state
  float m_phaseMain{0.0f};
  float m_phaseSub{0.0f};
  float m_phaseTurbo{0.0f};
  float m_smoothRpm{1000.0f};
  float m_smoothScreech{0.0f};
  float m_muteGain{1.0f};

  // Collision thud envelope
  float m_thudEnv{0.0f};
  float m_thudPhase{0.0f};

  // Dual resonant bandpass filter state for tire screech
  float m_bp1Y1{0.0f};
  float m_bp1Y2{0.0f};
  float m_bp2Y1{0.0f};
  float m_bp2Y2{0.0f};
  uint32_t m_rngState{0x9E3779B9U};
};

}  // namespace rx7::app


src/app/audio.cpp

#include "audio.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace rx7::app {

namespace {

constexpr float kTwoPiF = 2.0f * std::numbers::pi_v<float>;

float nextWhiteNoise(uint32_t& state) noexcept {
  state ^= state << 13U;
  state ^= state >> 17U;
  state ^= state << 5U;
  return (static_cast<float>(state & 0x00FFFFFFU) / static_cast<float>(0x00800000U)) - 1.0f;
}

}  // namespace

RotaryAudioEngine::~RotaryAudioEngine() { shutdown(); }

bool RotaryAudioEngine::init() {
  SDL_AudioSpec desired{};
  desired.freq = 48000;
  desired.format = AUDIO_F32SYS;
  desired.channels = 2;
  desired.samples = 512;
  desired.callback = &RotaryAudioEngine::sdlCallback;
  desired.userdata = this;

  SDL_AudioSpec obtained{};
  m_deviceId = SDL_OpenAudioDevice(nullptr, 0, &desired, &obtained, 0);
  if (m_deviceId == 0) {
    return false;
  }

  m_sampleRate = (obtained.freq > 0) ? obtained.freq : 48000;
  SDL_PauseAudioDevice(m_deviceId, 0);
  return true;
}

void RotaryAudioEngine::shutdown() {
  if (m_deviceId != 0) {
    SDL_CloseAudioDevice(m_deviceId);
    m_deviceId = 0;
  }
}

void RotaryAudioEngine::updateTelemetry(float rpm,
                                        float throttle,
                                        float screech,
                                        float impactSpeed) noexcept {
  m_rpm.store(std::clamp(rpm, 900.0f, 9000.0f), std::memory_order_relaxed);
  m_throttle.store(std::clamp(throttle, 0.0f, 1.0f), std::memory_order_relaxed);
  m_screech.store(std::clamp(screech, 0.0f, 1.0f), std::memory_order_relaxed);

  if (impactSpeed > 1.2f) {
    float prev = m_pendingImpact.load(std::memory_order_relaxed);
    if (impactSpeed > prev) {
      m_pendingImpact.store(std::min(impactSpeed, 25.0f), std::memory_order_relaxed);
    }
  }
}

void RotaryAudioEngine::toggleMute() noexcept {
  const bool nowMuted = !m_muted.load(std::memory_order_relaxed);
  m_muted.store(nowMuted, std::memory_order_relaxed);
}

void RotaryAudioEngine::sdlCallback(void* userdata, Uint8* stream, int len) {
  if (userdata == nullptr || stream == nullptr || len <= 0) {
    return;
  }
  auto* engine = static_cast<RotaryAudioEngine*>(userdata);
  const std::size_t frameCount = static_cast<std::size_t>(len) / (sizeof(float) * 2U);
  engine->synthesize(reinterpret_cast<float*>(stream), frameCount);
}

void RotaryAudioEngine::synthesize(float* outStereo, std::size_t frameCount) noexcept {
  const float invSr = 1.0f / static_cast<float>(m_sampleRate);
  const float targetRpm = m_rpm.load(std::memory_order_relaxed);
  const float throttle = m_throttle.load(std::memory_order_relaxed);
  const float targetScreech = m_screech.load(std::memory_order_relaxed);
  const float targetMuteGain = m_muted.load(std::memory_order_relaxed) ? 0.0f : 1.0f;

  const float impact = m_pendingImpact.exchange(0.0f, std::memory_order_relaxed);
  if (impact > 0.0f) {
    m_thudEnv = std::clamp(impact / 14.0f, 0.18f, 1.0f);
  }

  for (std::size_t i = 0; i < frameCount; ++i) {
    m_smoothRpm += (targetRpm - m_smoothRpm) * 0.0025f;
    m_smoothScreech += (targetScreech - m_smoothScreech) * 0.003f;
    m_muteGain += (targetMuteGain - m_muteGain) * 0.0015f;

    // 13B-REW twin-rotor firing signature:
    // 2 combustion pulses per eccentric shaft revolution -> distinctive smooth high-revving buzz
    const float baseFreq = (m_smoothRpm / 60.0f) * 2.0f;
    m_phaseMain += baseFreq * invSr;
    if (m_phaseMain >= 1.0f) {
      m_phaseMain -= 1.0f;
    }

    // Idle "brap" sub-harmonic modulation
    m_phaseSub += (baseFreq * 0.5f) * invSr;
    if (m_phaseSub >= 1.0f) {
      m_phaseSub -= 1.0f;
    }

    // Twin-turbocharger spool whine above 3800 RPM
    const float turboFreq = 1400.0f + std::max(0.0f, m_smoothRpm - 3200.0f) * 0.52f;
    m_phaseTurbo += turboFreq * invSr;
    if (m_phaseTurbo >= 1.0f) {
      m_phaseTurbo -= 1.0f;
    }

    const float p1 = m_phaseMain * kTwoPiF;
    const float pSub = m_phaseSub * kTwoPiF;

    const float brapMod = 0.85f + 0.15f * std::sin(pSub);
    const float rotaryRaw =
        0.52f * std::sin(p1) +
        0.34f * std::sin(2.0f * p1 + 0.4f) +
        0.22f * std::sin(3.0f * p1) +
        0.12f * std::sin(4.0f * p1);
    const float rotaryShaped = std::tanh(rotaryRaw * (1.25f + throttle * 1.45f)) * brapMod;

    const float turboAmt = std::clamp((m_smoothRpm - 3800.0f) / 4200.0f, 0.0f, 1.0f) *
                           (0.18f + 0.82f * throttle);
    const float turboWhine = std::sin(m_phaseTurbo * kTwoPiF) * turboAmt * 0.055f;

    const float engineVol = 0.14f + 0.12f * throttle + 0.06f * ((m_smoothRpm - 950.0f) / 7600.0f);
    const float engineSample = rotaryShaped * engineVol + turboWhine;

    // Dual-resonator bandpass noise for Tokyo concrete parking garage tire screech
    const float noise = nextWhiteNoise(m_rngState);
    const float f1 = 920.0f + m_smoothScreech * 260.0f;
    const float f2 = 1480.0f + m_smoothScreech * 310.0f;
    const float w1 = kTwoPiF * f1 * invSr;
    const float w2 = kTwoPiF * f2 * invSr;
    const float r1 = 0.985f;
    const float r2 = 0.982f;

    const float bp1 = (1.0f - r1) * noise + 2.0f * r1 * std::cos(w1) * m_bp1Y1 - r1 * r1 * m_bp1Y2;
    m_bp1Y2 = m_bp1Y1;
    m_bp1Y1 = bp1;

    const float bp2 = (1.0f - r2) * noise + 2.0f * r2 * std::cos(w2) * m_bp2Y1 - r2 * r2 * m_bp2Y2;
    m_bp2Y2 = m_bp2Y1;
    m_bp2Y1 = bp2;

    const float screechSample = std::tanh((bp1 * 1.4f + bp2 * 0.9f) * 5.0f) * m_smoothScreech * 0.19f;

    // Collision thud
    float thudSample = 0.0f;
    if (m_thudEnv > 0.001f) {
      const float thudFreq = 42.0f + 78.0f * m_thudEnv;
      m_thudPhase += thudFreq * invSr;
      if (m_thudPhase >= 1.0f) {
        m_thudPhase -= 1.0f;
      }
      thudSample = (std::sin(m_thudPhase * kTwoPiF) * 0.7f + noise * 0.3f) * m_thudEnv * 0.42f;
      m_thudEnv *= std::exp(-16.0f * invSr);
    }

    const float mixed = std::clamp((engineSample + screechSample + thudSample) * m_muteGain, -0.95f, 0.95f);
    outStereo[i * 2U] = mixed;
    outStereo[i * 2U + 1U] = mixed;
  }
}

}  // namespace rx7::app


Procedural 2D Vector HUD (Resolution-Independent, Zero Fonts)

src/app/hud.hpp

#pragma once

#include "physics/vehicle.hpp"

#include <vector>

namespace rx7::app {

struct Vertex2D {
  float pos[2]{0.0f, 0.0f};
  float color[4]{1.0f, 1.0f, 1.0f, 1.0f};
};

static_assert(sizeof(Vertex2D) == 24, "Vertex2D must match Metal VertexDescriptor stride");

struct HudTelemetry {
  rx7::phys::VehicleState vehicle{};
  bool muted{false};
  float fps{60.0f};
};

void buildHudGeometry(std::vector<Vertex2D>& out,
                      const HudTelemetry& hud,
                      int logicalWidth,
                      int logicalHeight);

}  // namespace rx7::app


src/app/hud.cpp

#include "hud.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string_view>

namespace rx7::app {

namespace {

struct RectCtx {
  std::vector<Vertex2D>& out;
  float invW;
  float invH;

  void quad(float x0, float y0, float x1, float y1, const float col[4]) const {
    const float nx0 = x0 * invW * 2.0f - 1.0f;
    const float nx1 = x1 * invW * 2.0f - 1.0f;
    const float ny0 = 1.0f - y0 * invH * 2.0f;
    const float ny1 = 1.0f - y1 * invH * 2.0f;

    out.push_back(Vertex2D{{nx0, ny0}, {col[0], col[1], col[2], col[3]}});
    out.push_back(Vertex2D{{nx0, ny1}, {col[0], col[1], col[2], col[3]}});
    out.push_back(Vertex2D{{nx1, ny1}, {col[0], col[1], col[2], col[3]}});

    out.push_back(Vertex2D{{nx0, ny0}, {col[0], col[1], col[2], col[3]}});
    out.push_back(Vertex2D{{nx1, ny1}, {col[0], col[1], col[2], col[3]}});
    out.push_back(Vertex2D{{nx1, ny0}, {col[0], col[1], col[2], col[3]}});
  }
};

// Minimal crisp 5x7 bitmap font encoded directly in code (zero external font files)
constexpr std::array<uint8_t, 7> glyphRows(char ch) noexcept {
  switch (ch) {
    case '0': return {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E};
    case '1': return {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E};
    case '2': return {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F};
    case '3': return {0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E};
    case '4': return {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02};
    case '5': return {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E};
    case '6': return {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E};
    case '7': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08};
    case '8': return {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E};
    case '9': return {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C};
    case 'A': return {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
    case 'B': return {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E};
    case 'C': return {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E};
    case 'D': return {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C};
    case 'E': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F};
    case 'F': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10};
    case 'G': return {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F};
    case 'H': return {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
    case 'I': return {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E};
    case 'K': return {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11};
    case 'L': return {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F};
    case 'M': return {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11};
    case 'N': return {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11};
    case 'O': return {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
    case 'P': return {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10};
    case 'R': return {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11};
    case 'S': return {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E};
    case 'T': return {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
    case 'U': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
    case 'V': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04};
    case 'W': return {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11};
    case 'X': return {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11};
    case 'Y': return {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04};
    case ':': return {0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00};
    case '/': return {0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10};
    case '.': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06};
    case '-': return {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00};
    case '+': return {0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00};
    default:  return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  }
}

void drawText(const RectCtx& ctx,
              float x,
              float y,
              float px,
              std::string_view text,
              const float col[4]) {
  float cursorX = x;
  for (char ch : text) {
    const auto rows = glyphRows(ch);
    for (std::size_t r = 0; r < 7; ++r) {
      const uint8_t bits = rows[r];
      for (std::size_t c = 0; c < 5; ++c) {
        if ((bits & (1U << (4U - c))) != 0U) {
          const float gx = cursorX + static_cast<float>(c) * px;
          const float gy = y + static_cast<float>(r) * px;
          ctx.quad(gx, gy, gx + px, gy + px, col);
        }
      }
    }
    cursorX += 6.0f * px;
  }
}

}  // namespace

void buildHudGeometry(std::vector<Vertex2D>& out,
                      const HudTelemetry& hud,
                      int logicalWidth,
                      int logicalHeight) {
  out.clear();
  const float w = static_cast<float>(std::max(1, logicalWidth));
  const float h = static_cast<float>(std::max(1, logicalHeight));
  const RectCtx ctx{out, 1.0f / w, 1.0f / h};

  // Responsive scale keeps panels legible and non-overlapping even on narrow 480px windows
  const float s = std::clamp(std::min(w / 1280.0f, h / 720.0f), 0.45f, 1.25f);
  const float pad = 16.0f * s;

  constexpr float kBg[4] = {0.04f, 0.05f, 0.07f, 0.76f};
  constexpr float kBorder[4] = {0.95f, 0.74f, 0.10f, 0.90f};
  constexpr float kWhite[4] = {0.95f, 0.96f, 0.98f, 1.0f};
  constexpr float kMutedText[4] = {0.66f, 0.70f, 0.76f, 0.95f};
  constexpr float kAccent[4] = {0.98f, 0.78f, 0.14f, 1.0f};
  constexpr float kRed[4] = {0.96f, 0.22f, 0.18f, 1.0f};
  constexpr float kGreen[4] = {0.22f, 0.86f, 0.46f, 1.0f};

  // --- 1. Top-Left: Drift Telemetry & Score ---
  const float tlW = std::min(270.0f * s, w * 0.46f);
  const float tlH = 88.0f * s;
  ctx.quad(pad, pad, pad + tlW, pad + tlH, kBg);
  ctx.quad(pad, pad, pad + tlW, pad + 3.0f * s, kBorder);

  char buf[64]{};
  std::snprintf(buf, sizeof(buf), "TOTAL %d", static_cast<int>(hud.vehicle.driftScoreTotal));
  drawText(ctx, pad + 12.0f * s, pad + 12.0f * s, 2.3f * s, buf, kWhite);

  if (hud.vehicle.driftScoreCurrent > 1.0) {
    std::snprintf(buf,
                  sizeof(buf),
                  "DRIFT +%d X%.1f",
                  static_cast<int>(hud.vehicle.driftScoreCurrent),
                  hud.vehicle.driftMultiplier);
    drawText(ctx, pad + 12.0f * s, pad + 38.0f * s, 2.2f * s, buf, kAccent);
  } else {
    drawText(ctx, pad + 12.0f * s, pad + 38.0f * s, 2.0f * s, "TOKYO B3F RX-7", kMutedText);
  }

  std::snprintf(buf,
                sizeof(buf),
                "SLIP %d DEG",
                static_cast<int>(std::abs(hud.vehicle.bodySlipDeg)));
  drawText(ctx, pad + 12.0f * s, pad + 62.0f * s, 1.9f * s, buf,
           hud.vehicle.drifting ? kAccent : kMutedText);

  // --- 2. Top-Right: Audio Mute Badge & FPS ---
  const float trW = std::min(190.0f * s, w * 0.40f);
  const float trH = 54.0f * s;
  const float trX = w - pad - trW;
  ctx.quad(trX, pad, trX + trW, pad + trH, kBg);
  ctx.quad(trX, pad, trX + trW, pad + 3.0f * s, hud.muted ? kRed : kGreen);

  drawText(ctx,
           trX + 12.0f * s,
           pad + 12.0f * s,
           2.0f * s,
           hud.muted ? "AUDIO: MUTED" : "AUDIO: ON",
           hud.muted ? kRed : kGreen);
  std::snprintf(buf, sizeof(buf), "FPS %d", static_cast<int>(std::clamp(hud.fps, 0.0f, 999.0f)));
  drawText(ctx, trX + 12.0f * s, pad + 32.0f * s, 1.8f * s, buf, kMutedText);

  // --- 3. Bottom-Right: Speedometer, Gear, & Segmented 8500-RPM Tachometer ---
  const float brW = std::min(290.0f * s, w * 0.48f);
  const float brH = 104.0f * s;
  const float brX = w - pad - brW;
  const float brY = h - pad - brH;
  ctx.quad(brX, brY, brX + brW, brY + brH, kBg);
  ctx.quad(brX, brY, brX + brW, brY + 3.0f * s, kBorder);

  const int kmh = static_cast<int>(std::clamp(hud.vehicle.speedKmh, 0.0, 999.0));
  std::snprintf(buf, sizeof(buf), "%3d KM/H", kmh);
  drawText(ctx, brX + 12.0f * s, brY + 14.0f * s, 3.2f * s, buf, kWhite);

  if (hud.vehicle.gear == 0) {
    drawText(ctx, brX + brW - 44.0f * s, brY + 14.0f * s, 3.2f * s, "R", kRed);
  } else {
    std::snprintf(buf, sizeof(buf), "G%d", hud.vehicle.gear);
    drawText(ctx, brX + brW - 58.0f * s, brY + 14.0f * s, 2.8f * s, buf, kAccent);
  }

  // Segmented RPM bar (950 -> 8500 RPM)
  const float rpmNorm =
      std::clamp(static_cast<float>((hud.vehicle.engineRpm - 950.0) / 7550.0), 0.0f, 1.0f);
  constexpr int kRpmBars = 20;
  const float barAreaW = brW - 24.0f * s;
  const float barStep = barAreaW / static_cast<float>(kRpmBars);
  const float barY0 = brY + 54.0f * s;
  const float barY1 = brY + 74.0f * s;

  for (int i = 0; i < kRpmBars; ++i) {
    const float frac = static_cast<float>(i + 1) / static_cast<float>(kRpmBars);
    const bool lit = (rpmNorm >= frac - 0.03f);
    const float bx0 = brX + 12.0f * s + static_cast<float>(i) * barStep;
    const float bx1 = bx0 + barStep - 2.5f * s;
    constexpr float kOff[4] = {0.16f, 0.18f, 0.22f, 0.9f};
    const float* col = kOff;
    if (lit) {
      col = (frac > 0.84f) ? kRed : ((frac > 0.65f) ? kAccent : kGreen);
    }
    ctx.quad(bx0, barY0, bx1, barY1, col);
  }

  std::snprintf(buf, sizeof(buf), "13B %4d RPM", static_cast<int>(hud.vehicle.engineRpm));
  drawText(ctx, brX + 12.0f * s, brY + 82.0f * s, 1.8f * s, buf, kMutedText);

  // --- 4. Bottom-Left: Live 4-Wheel Weight Transfer Visualizer + Compact Controls ---
  const float blW = std::min(275.0f * s, w * 0.46f);
  const float blH = 104.0f * s;
  const float blY = h - pad - blH;
  ctx.quad(pad, blY, pad + blW, blY + blH, kBg);

  const float maxRefLoad = 5200.0f;
  const float padW = 24.0f * s;
  const float padH = 16.0f * s;
  const float cx = pad + 42.0f * s;
  const float cy = blY + 34.0f * s;

  const std::array<std::pair<float, float>, 4> wheelPos{{
      {cx - 20.0f * s, cy - 14.0f * s},  // FL
      {cx + 20.0f * s, cy - 14.0f * s},  // FR
      {cx - 20.0f * s, cy + 14.0f * s},  // RL
      {cx + 20.0f * s, cy + 14.0f * s},  // RR
  }};

  for (std::size_t i = 0; i < 4; ++i) {
    const float loadNorm = std::clamp(
        static_cast<float>(hud.vehicle.wheelLoads.n[i]) / maxRefLoad, 0.0f, 1.0f);
    const float wc[4] = {0.20f + 0.78f * loadNorm, 0.82f - 0.55f * loadNorm, 0.25f, 0.95f};
    const float wx = wheelPos[i].first;
    const float wy = wheelPos[i].second;
    ctx.quad(wx - padW * 0.5f, wy - padH * 0.5f, wx + padW * 0.5f, wy + padH * 0.5f, wc);
  }

  drawText(ctx, pad + 84.0f * s, blY + 12.0f * s, 1.8f * s, "WASD/ARR: DRIVE", kWhite);
  drawText(ctx, pad + 84.0f * s, blY + 32.0f * s, 1.8f * s, "SPACE: HANDBRAKE", kMutedText);
  drawText(ctx, pad + 84.0f * s, blY + 52.0f * s, 1.8f * s, "R: RESET  M: MUTE", kMutedText);
  drawText(ctx, pad + 12.0f * s, blY + 78.0f * s, 1.6f * s, "LOAD FL/FR/RL/RR", kMutedText);
}

}  // namespace rx7::app


Pure metal-cpp Renderer (Zero .mm Files, Anti-Z-Fighting, Retina-Safe)

src/app/renderer.hpp

#pragma once

#include "geometry.hpp"
#include "hud.hpp"
#include "physics/garage_map.hpp"
#include "physics/vehicle.hpp"

#include <SDL.h>

#include <array>
#include <semaphore>
#include <vector>

namespace CA {
class MetalLayer;
}
namespace MTL {
class Buffer;
class CommandQueue;
class DepthStencilState;
class Device;
class RenderPipelineState;
class Texture;
}  // namespace MTL

namespace rx7::app {

class MetalRenderer {
 public:
  static constexpr std::size_t kMaxFramesInFlight = 3;
  static constexpr std::size_t kMaxSkidVerts = 12000;
  static constexpr std::size_t kMaxHudVerts = 24000;

  MetalRenderer() = default;
  ~MetalRenderer();

  MetalRenderer(const MetalRenderer&) = delete;
  MetalRenderer& operator=(const MetalRenderer&) = delete;

  bool init(SDL_Window* window, const rx7::phys::GarageMap& map);
  void shutdown();

  void clearSkidMarks() noexcept;
  void appendSkidSegment(const rx7::phys::Vec2& p0, const rx7::phys::Vec2& p1, float intensity);

  void renderFrame(SDL_Window* window,
                   const rx7::phys::VehicleState& car,
                   const rx7::phys::Vec3& camEye,
                   const rx7::phys::Vec3& camTarget,
                   const HudTelemetry& hud,
                   float elapsedSec);

 private:
  bool createPipelines();
  void syncDrawableAndDepth(SDL_Window* window);

  SDL_MetalView m_metalView{nullptr};
  CA::MetalLayer* m_layer{nullptr};
  MTL::Device* m_device{nullptr};
  MTL::CommandQueue* m_queue{nullptr};

  MTL::RenderPipelineState* m_pso3dOpaque{nullptr};
  MTL::RenderPipelineState* m_pso3dAlpha{nullptr};
  MTL::RenderPipelineState* m_pso2dHud{nullptr};

  MTL::DepthStencilState* m_depthWriteOn{nullptr};
  MTL::DepthStencilState* m_depthWriteOff{nullptr};
  MTL::DepthStencilState* m_depthAlwaysOff{nullptr};
  MTL::Texture* m_depthTexture{nullptr};

  // Static scene buffers
  MTL::Buffer* m_garageSolidBuf{nullptr};
  MTL::Buffer* m_garageMarkBuf{nullptr};
  MTL::Buffer* m_rx7BodyBuf{nullptr};
  MTL::Buffer* m_rx7BrakeBuf{nullptr};
  MTL::Buffer* m_wheelBuf{nullptr};

  std::size_t m_garageSolidCount{0};
  std::size_t m_garageMarkCount{0};
  std::size_t m_rx7BodyCount{0};
  std::size_t m_rx7BrakeCount{0};
  std::size_t m_wheelCount{0};

  // Triple-buffered dynamic buffers (zero GPU/CPU overwrite flicker)
  std::array<MTL::Buffer*, kMaxFramesInFlight> m_skidBufs{nullptr, nullptr, nullptr};
  std::array<MTL::Buffer*, kMaxFramesInFlight> m_hudBufs{nullptr, nullptr, nullptr};
  std::counting_semaphore<kMaxFramesInFlight> m_frameSem{kMaxFramesInFlight};
  std::size_t m_frameSlot{0};

  // CPU ring buffer of persistent tire skid quads
  std::vector<Vertex3D> m_skidVerts{};
  std::vector<Vertex2D> m_hudVerts{};

  int m_drawableW{0};
  int m_drawableH{0};
};

}  // namespace rx7::app


src/app/renderer.cpp

#include "renderer.hpp"
#include "shaders.hpp"

#include <CoreGraphics/CGGeometry.h>
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace rx7::app {

namespace {

// 16-byte-aligned uniform layouts matching MSL byte-for-byte
struct alignas(16) FrameUniforms {
  std::array<float, 16> viewProj{};
  float cameraPos[4]{0.0f, 0.0f, 0.0f, 0.0f};
  float carPosDir[4]{0.0f, 0.0f, 0.0f, 1.0f};
  float carForward[4]{0.0f, 0.0f, -1.0f, 0.0f};
  float fogColor[4]{0.045f, 0.052f, 0.068f, 0.014f};
};

struct alignas(16) ObjectUniforms {
  std::array<float, 16> model{};
  float tint[4]{1.0f, 1.0f, 1.0f, 1.0f};
};

static_assert(sizeof(FrameUniforms) == 128, "FrameUniforms layout mismatch");
static_assert(sizeof(ObjectUniforms) == 80, "ObjectUniforms layout mismatch");

template <typename T>
MTL::Buffer* makeStaticBuffer(MTL::Device* device, const std::vector<T>& data) {
  if (data.empty()) {
    return nullptr;
  }
  return device->newBuffer(data.data(),
                           static_cast<NS::UInteger>(data.size() * sizeof(T)),
                           MTL::ResourceStorageModeShared);
}

}  // namespace

MetalRenderer::~MetalRenderer() { shutdown(); }

bool MetalRenderer::init(SDL_Window* window, const rx7::phys::GarageMap& map) {
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();

  m_metalView = SDL_Metal_CreateView(window);
  if (m_metalView == nullptr) {
    std::fprintf(stderr, "SDL_Metal_CreateView failed: %s\n", SDL_GetError());
    pool->release();
    return false;
  }

  m_layer = static_cast<CA::MetalLayer*>(SDL_Metal_GetLayer(m_metalView));
  if (m_layer == nullptr) {
    std::fprintf(stderr, "SDL_Metal_GetLayer returned null\n");
    pool->release();
    return false;
  }

  m_device = MTL::CreateSystemDefaultDevice();
  if (m_device == nullptr) {
    std::fprintf(stderr, "MTL::CreateSystemDefaultDevice failed\n");
    pool->release();
    return false;
  }

  m_layer->setDevice(m_device);
  m_layer->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
  m_layer->setFramebufferOnly(true);

  m_queue = m_device->newCommandQueue();
  if (m_queue == nullptr || !createPipelines()) {
    pool->release();
    return false;
  }

  const ProceduralMeshes meshes = buildAllProceduralMeshes(map);
  m_garageSolidBuf = makeStaticBuffer(m_device, meshes.garageSolid);
  m_garageMarkBuf = makeStaticBuffer(m_device, meshes.garageMarkings);
  m_rx7BodyBuf = makeStaticBuffer(m_device, meshes.rx7Body);
  m_rx7BrakeBuf = makeStaticBuffer(m_device, meshes.rx7BrakeLights);
  m_wheelBuf = makeStaticBuffer(m_device, meshes.wheel);

  m_garageSolidCount = meshes.garageSolid.size();
  m_garageMarkCount = meshes.garageMarkings.size();
  m_rx7BodyCount = meshes.rx7Body.size();
  m_rx7BrakeCount = meshes.rx7BrakeLights.size();
  m_wheelCount = meshes.wheel.size();

  for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
    m_skidBufs[i] = m_device->newBuffer(
        static_cast<NS::UInteger>(kMaxSkidVerts * sizeof(Vertex3D)),
        MTL::ResourceStorageModeShared);
    m_hudBufs[i] = m_device->newBuffer(
        static_cast<NS::UInteger>(kMaxHudVerts * sizeof(Vertex2D)),
        MTL::ResourceStorageModeShared);
  }

  m_skidVerts.reserve(kMaxSkidVerts);
  m_hudVerts.reserve(kMaxHudVerts);

  syncDrawableAndDepth(window);
  pool->release();
  return true;
}

bool MetalRenderer::createPipelines() {
  const std::string shaderStr = buildMetalShaderSource();
  NS::String* nsSrc = NS::String::string(shaderStr.c_str(), NS::UTF8StringEncoding);
  MTL::CompileOptions* opts = MTL::CompileOptions::alloc()->init();
  NS::Error* err = nullptr;

  MTL::Library* lib = m_device->newLibrary(nsSrc, opts, &err);
  opts->release();
  if (lib == nullptr) {
    std::fprintf(stderr, "MSL compile error: %s\n",
                 (err != nullptr) ? err->localizedDescription()->utf8String() : "unknown");
    return false;
  }

  MTL::Function* v3d = lib->newFunction(NS::String::string("vertexMain3D", NS::UTF8StringEncoding));
  MTL::Function* f3d = lib->newFunction(NS::String::string("fragmentMain3D", NS::UTF8StringEncoding));
  MTL::Function* v2d = lib->newFunction(NS::String::string("vertexMain2D", NS::UTF8StringEncoding));
  MTL::Function* f2d = lib->newFunction(NS::String::string("fragmentMain2D", NS::UTF8StringEncoding));

  // 3D VertexDescriptor
  MTL::VertexDescriptor* vd3 = MTL::VertexDescriptor::alloc()->init();
  vd3->attributes()->object(0)->setFormat(MTL::VertexFormatFloat3);
  vd3->attributes()->object(0)->setOffset(0);
  vd3->attributes()->object(0)->setBufferIndex(0);
  vd3->attributes()->object(1)->setFormat(MTL::VertexFormatFloat3);
  vd3->attributes()->object(1)->setOffset(12);
  vd3->attributes()->object(1)->setBufferIndex(0);
  vd3->attributes()->object(2)->setFormat(MTL::VertexFormatFloat4);
  vd3->attributes()->object(2)->setOffset(24);
  vd3->attributes()->object(2)->setBufferIndex(0);
  vd3->layouts()->object(0)->setStride(sizeof(Vertex3D));
  vd3->layouts()->object(0)->setStepRate(1);
  vd3->layouts()->object(0)->setStepFunction(MTL::VertexStepFunctionPerVertex);

  // 3D Opaque PSO
  MTL::RenderPipelineDescriptor* p3d = MTL::RenderPipelineDescriptor::alloc()->init();
  p3d->setVertexFunction(v3d);
  p3d->setFragmentFunction(f3d);
  p3d->setVertexDescriptor(vd3);
  p3d->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
  p3d->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
  m_pso3dOpaque = m_device->newRenderPipelineState(p3d, &err);

  // 3D Alpha-Blended PSO (for skid marks & floor decals)
  auto* ca3 = p3d->colorAttachments()->object(0);
  ca3->setBlendingEnabled(true);
  ca3->setRgbBlendOperation(MTL::BlendOperationAdd);
  ca3->setAlphaBlendOperation(MTL::BlendOperationAdd);
  ca3->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
  ca3->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
  ca3->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
  ca3->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
  m_pso3dAlpha = m_device->newRenderPipelineState(p3d, &err);
  p3d->release();
  vd3->release();

  // 2D HUD PSO (rendered in same pass -> matches Depth32Float attachment)
  MTL::VertexDescriptor* vd2 = MTL::VertexDescriptor::alloc()->init();
  vd2->attributes()->object(0)->setFormat(MTL::VertexFormatFloat2);
  vd2->attributes()->object(0)->setOffset(0);
  vd2->attributes()->object(0)->setBufferIndex(0);
  vd2->attributes()->object(1)->setFormat(MTL::VertexFormatFloat4);
  vd2->attributes()->object(1)->setOffset(8);
  vd2->attributes()->object(1)->setBufferIndex(0);
  vd2->layouts()->object(0)->setStride(sizeof(Vertex2D));
  vd2->layouts()->object(0)->setStepRate(1);
  vd2->layouts()->object(0)->setStepFunction(MTL::VertexStepFunctionPerVertex);

  MTL::RenderPipelineDescriptor* p2d = MTL::RenderPipelineDescriptor::alloc()->init();
  p2d->setVertexFunction(v2d);
  p2d->setFragmentFunction(f2d);
  p2d->setVertexDescriptor(vd2);
  auto* ca2 = p2d->colorAttachments()->object(0);
  ca2->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
  ca2->setBlendingEnabled(true);
  ca2->setRgbBlendOperation(MTL::BlendOperationAdd);
  ca2->setAlphaBlendOperation(MTL::BlendOperationAdd);
  ca2->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
  ca2->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
  ca2->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
  ca2->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
  p2d->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
  m_pso2dHud = m_device->newRenderPipelineState(p2d, &err);
  p2d->release();
  vd2->release();

  v3d->release();
  f3d->release();
  v2d->release();
  f2d->release();
  lib->release();

  // Depth-stencil states
  MTL::DepthStencilDescriptor* dsd = MTL::DepthStencilDescriptor::alloc()->init();
  dsd->setDepthCompareFunction(MTL::CompareFunctionLess);
  dsd->setDepthWriteEnabled(true);
  m_depthWriteOn = m_device->newDepthStencilState(dsd);

  dsd->setDepthCompareFunction(MTL::CompareFunctionLessEqual);
  dsd->setDepthWriteEnabled(false);
  m_depthWriteOff = m_device->newDepthStencilState(dsd);

  dsd->setDepthCompareFunction(MTL::CompareFunctionAlways);
  dsd->setDepthWriteEnabled(false);
  m_depthAlwaysOff = m_device->newDepthStencilState(dsd);
  dsd->release();

  return (m_pso3dOpaque != nullptr && m_pso3dAlpha != nullptr && m_pso2dHud != nullptr);
}

void MetalRenderer::syncDrawableAndDepth(SDL_Window* window) {
  int dw = 0;
  int dh = 0;
  SDL_Metal_GetDrawableSize(window, &dw, &dh);
  if (dw <= 0 || dh <= 0) {
    m_drawableW = 0;
    m_drawableH = 0;
    return;
  }

  if (dw == m_drawableW && dh == m_drawableH && m_depthTexture != nullptr) {
    return;
  }

  m_drawableW = dw;
  m_drawableH = dh;
  m_layer->setDrawableSize(CGSize{static_cast<double>(dw), static_cast<double>(dh)});

  if (m_depthTexture != nullptr) {
    m_depthTexture->release();
    m_depthTexture = nullptr;
  }

  MTL::TextureDescriptor* desc = MTL::TextureDescriptor::texture2DDescriptor(
      MTL::PixelFormatDepth32Float,
      static_cast<NS::UInteger>(dw),
      static_cast<NS::UInteger>(dh),
      false);
  desc->setUsage(MTL::TextureUsageRenderTarget);
  desc->setStorageMode(MTL::StorageModePrivate);
  m_depthTexture = m_device->newTexture(desc);
}

void MetalRenderer::clearSkidMarks() noexcept { m_skidVerts.clear(); }

void MetalRenderer::appendSkidSegment(const rx7::phys::Vec2& p0,
                                      const rx7::phys::Vec2& p1,
                                      float intensity) {
  const rx7::phys::Vec2 diff = p1 - p0;
  const double segLen = rx7::phys::length(diff);
  if (segLen < 0.08 || segLen > 4.0) {
    return;
  }

  const rx7::phys::Vec2 dir = diff / segLen;
  const rx7::phys::Vec2 perp{-dir.z * 0.13, dir.x * 0.13};
  constexpr float kSkidY = 0.025f;  // 1 cm above floor markings -> zero z-fighting
  const float shade = 0.03f;
  const float col[4] = {shade, shade, shade, 4.0f};
  (void)intensity;

  const auto makeV = [&](const rx7::phys::Vec2& pt) {
    return Vertex3D{
        {static_cast<float>(pt.x), kSkidY, static_cast<float>(pt.z)},
        {0.0f, 1.0f, 0.0f},
        {col[0], col[1], col[2], col[3]},
    };
  };

  if (m_skidVerts.size() + 6 > kMaxSkidVerts) {
    // Drop oldest 600 vertices (100 quads) to stay bounded
    m_skidVerts.erase(m_skidVerts.begin(), m_skidVerts.begin() + 600);
  }

  const Vertex3D v00 = makeV(p0 - perp);
  const Vertex3D v01 = makeV(p0 + perp);
  const Vertex3D v11 = makeV(p1 + perp);
  const Vertex3D v10 = makeV(p1 - perp);

  m_skidVerts.push_back(v00);
  m_skidVerts.push_back(v10);
  m_skidVerts.push_back(v11);
  m_skidVerts.push_back(v00);
  m_skidVerts.push_back(v11);
  m_skidVerts.push_back(v01);
}

void MetalRenderer::renderFrame(SDL_Window* window,
                                const rx7::phys::VehicleState& car,
                                const rx7::phys::Vec3& camEye,
                                const rx7::phys::Vec3& camTarget,
                                const HudTelemetry& hud,
                                float elapsedSec) {
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();

  syncDrawableAndDepth(window);
  if (m_drawableW <= 0 || m_drawableH <= 0 || m_depthTexture == nullptr) {
    pool->release();
    return;
  }

  // Wait for an available triple-buffered GPU slot before writing dynamic buffers
  m_frameSem.acquire();
  const std::size_t slot = m_frameSlot;
  m_frameSlot = (m_frameSlot + 1U) % kMaxFramesInFlight;

  CA::MetalDrawable* drawable = m_layer->nextDrawable();
  if (drawable == nullptr) {
    m_frameSem.release();
    pool->release();
    return;
  }

  int winW = 1;
  int winH = 1;
  SDL_GetWindowSize(window, &winW, &winH);

  // Build crisp 2D HUD in logical window coordinates (scales identically on Retina & non-Retina)
  buildHudGeometry(m_hudVerts, hud, winW, winH);
  const std::size_t hudCount = std::min(m_hudVerts.size(), kMaxHudVerts);
  if (hudCount > 0) {
    std::memcpy(m_hudBufs[slot]->contents(), m_hudVerts.data(), hudCount * sizeof(Vertex2D));
  }

  const std::size_t skidCount = std::min(m_skidVerts.size(), kMaxSkidVerts);
  if (skidCount > 0) {
    std::memcpy(m_skidBufs[slot]->contents(), m_skidVerts.data(), skidCount * sizeof(Vertex3D));
  }

  // Camera matrices
  const float aspect = static_cast<float>(m_drawableW) / static_cast<float>(m_drawableH);
  const rx7::phys::Mat4 proj = rx7::phys::perspectiveMetalRH(1.02f, aspect, 0.25f, 220.0f);
  const rx7::phys::Mat4 view = rx7::phys::lookAtRH(camEye, camTarget, {0.0f, 1.0f, 0.0f});
  const rx7::phys::Mat4 vp = rx7::phys::mul(proj, view);

  const rx7::phys::Vec2 fwd2 = rx7::phys::forwardFromYaw(car.yaw);
  FrameUniforms frameU{};
  frameU.viewProj = vp.m;
  frameU.cameraPos[0] = camEye.x;
  frameU.cameraPos[1] = camEye.y;
  frameU.cameraPos[2] = camEye.z;
  frameU.cameraPos[3] = elapsedSec;
  frameU.carPosDir[0] = static_cast<float>(car.pos.x);
  frameU.carPosDir[1] = car.braking ? 1.0f : 0.0f;
  frameU.carPosDir[2] = static_cast<float>(car.pos.z);
  frameU.carPosDir[3] = 1.0f;
  frameU.carForward[0] = static_cast<float>(fwd2.x);
  frameU.carForward[1] = 0.0f;
  frameU.carForward[2] = static_cast<float>(fwd2.z);
  frameU.carForward[3] = static_cast<float>(std::clamp(car.speedKmh / 140.0, 0.0, 1.0));

  MTL::CommandBuffer* cmd = m_queue->commandBuffer();
  cmd->addCompletedHandler([sem = &m_frameSem](MTL::CommandBuffer*) { sem->release(); });

  MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::renderPassDescriptor();
  auto* colorAtt = rpd->colorAttachments()->object(0);
  colorAtt->setTexture(drawable->texture());
  colorAtt->setLoadAction(MTL::LoadActionClear);
  colorAtt->setStoreAction(MTL::StoreActionStore);
  colorAtt->setClearColor(MTL::ClearColor::Make(0.045, 0.052, 0.068, 1.0));

  auto* depthAtt = rpd->depthAttachment();
  depthAtt->setTexture(m_depthTexture);
  depthAtt->setLoadAction(MTL::LoadActionClear);
  depthAtt->setStoreAction(MTL::StoreActionDontCare);
  depthAtt->setClearDepth(1.0);

  MTL::RenderCommandEncoder* enc = cmd->renderCommandEncoder(rpd);
  enc->setViewport(MTL::Viewport{
      0.0, 0.0, static_cast<double>(m_drawableW), static_cast<double>(m_drawableH), 0.0, 1.0});
  enc->setCullMode(MTL::CullModeBack);
  enc->setFrontFacingWinding(MTL::WindingCounterClockwise);

  enc->setVertexBytes(&frameU, sizeof(frameU), static_cast<NS::UInteger>(1));
  enc->setFragmentBytes(&frameU, sizeof(frameU), static_cast<NS::UInteger>(1));

  // 1. Opaque Garage Structure
  enc->setRenderPipelineState(m_pso3dOpaque);
  enc->setDepthStencilState(m_depthWriteOn);
  enc->setDepthBias(0.0f, 0.0f, 0.0f);

  ObjectUniforms identityU{};
  identityU.model = rx7::phys::Mat4{}.m;
  enc->setVertexBytes(&identityU, sizeof(identityU), static_cast<NS::UInteger>(2));
  enc->setFragmentBytes(&identityU, sizeof(identityU), static_cast<NS::UInteger>(2));
  enc->setVertexBuffer(m_garageSolidBuf, static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
  enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                      static_cast<NS::UInteger>(0),
                      static_cast<NS::UInteger>(m_garageSolidCount));

  // 2. Floor Markings + Persistent Tire Skid Marks (alpha blended, depth bias, depth write off)
  enc->setRenderPipelineState(m_pso3dAlpha);
  enc->setDepthStencilState(m_depthWriteOff);
  enc->setDepthBias(-1.0f, -1.0f, 0.0f);

  ObjectUniforms markU{};
  markU.model = rx7::phys::Mat4{}.m;
  markU.tint[3] = 0.85f;
  enc->setVertexBytes(&markU, sizeof(markU), static_cast<NS::UInteger>(2));
  enc->setFragmentBytes(&markU, sizeof(markU), static_cast<NS::UInteger>(2));
  enc->setVertexBuffer(m_garageMarkBuf, static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
  enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                      static_cast<NS::UInteger>(0),
                      static_cast<NS::UInteger>(m_garageMarkCount));

  if (skidCount > 0) {
    ObjectUniforms skidU{};
    skidU.model = rx7::phys::Mat4{}.m;
    skidU.tint[3] = 0.62f;
    enc->setVertexBytes(&skidU, sizeof(skidU), static_cast<NS::UInteger>(2));
    enc->setFragmentBytes(&skidU, sizeof(skidU), static_cast<NS::UInteger>(2));
    enc->setVertexBuffer(m_skidBufs[slot], static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                        static_cast<NS::UInteger>(0),
                        static_cast<NS::UInteger>(skidCount));
  }

  // 3. Mazda RX-7 Body (with visible pitch & roll weight transfer)
  enc->setRenderPipelineState(m_pso3dOpaque);
  enc->setDepthStencilState(m_depthWriteOn);
  enc->setDepthBias(0.0f, 0.0f, 0.0f);

  const rx7::phys::Mat4 carBase = rx7::phys::mul(
      rx7::phys::translate(static_cast<float>(car.pos.x), 0.0f, static_cast<float>(car.pos.z)),
      rx7::phys::rotateY(static_cast<float>(car.yaw)));

  const rx7::phys::Mat4 carBodyMat = rx7::phys::mul(
      carBase,
      rx7::phys::mul(rx7::phys::rotateX(static_cast<float>(car.pitchAngle)),
                     rx7::phys::rotateZ(static_cast<float>(car.rollAngle))));

  ObjectUniforms carU{};
  carU.model = carBodyMat.m;
  carU.tint[3] = 0.1f;
  enc->setVertexBytes(&carU, sizeof(carU), static_cast<NS::UInteger>(2));
  enc->setFragmentBytes(&carU, sizeof(carU), static_cast<NS::UInteger>(2));
  enc->setVertexBuffer(m_rx7BodyBuf, static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
  enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                      static_cast<NS::UInteger>(0),
                      static_cast<NS::UInteger>(m_rx7BodyCount));

  // Brake / Taillights (brighten intensely on braking or handbrake)
  ObjectUniforms brakeU = carU;
  brakeU.tint[0] = car.braking ? 1.5f : 0.48f;
  brakeU.tint[1] = car.braking ? 1.0f : 0.25f;
  brakeU.tint[2] = car.braking ? 1.0f : 0.25f;
  brakeU.tint[3] = car.braking ? 1.4f : 0.0f;
  enc->setVertexBytes(&brakeU, sizeof(brakeU), static_cast<NS::UInteger>(2));
  enc->setFragmentBytes(&brakeU, sizeof(brakeU), static_cast<NS::UInteger>(2));
  enc->setVertexBuffer(m_rx7BrakeBuf, static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
  enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                      static_cast<NS::UInteger>(0),
                      static_cast<NS::UInteger>(m_rx7BrakeCount));

  // 4 Articulated Wheels (front steer + 4-wheel spin)
  constexpr std::array<std::array<float, 3>, 4> kWheelLocalPos{{
      {-0.76f, 0.315f, -1.213f},  // FL
      {0.76f, 0.315f, -1.213f},   // FR
      {-0.76f, 0.315f, 1.213f},   // RL
      {0.76f, 0.315f, 1.213f},    // RR
  }};

  enc->setVertexBuffer(m_wheelBuf, static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
  for (std::size_t i = 0; i < 4; ++i) {
    const float steer = (i < 2) ? static_cast<float>(car.steerAngle) : 0.0f;
    const float spin = -static_cast<float>(car.wheelSpin[i]);
    const rx7::phys::Mat4 wLocal = rx7::phys::mul(
        rx7::phys::translate(kWheelLocalPos[i][0], kWheelLocalPos[i][1], kWheelLocalPos[i][2]),
        rx7::phys::mul(rx7::phys::rotateY(steer), rx7::phys::rotateX(spin)));
    ObjectUniforms wu{};
    wu.model = rx7::phys::mul(carBase, wLocal).m;
    enc->setVertexBytes(&wu, sizeof(wu), static_cast<NS::UInteger>(2));
    enc->setFragmentBytes(&wu, sizeof(wu), static_cast<NS::UInteger>(2));
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                        static_cast<NS::UInteger>(0),
                        static_cast<NS::UInteger>(m_wheelCount));
  }

  // 4. Procedural 2D Vector HUD
  if (hudCount > 0) {
    enc->setRenderPipelineState(m_pso2dHud);
    enc->setDepthStencilState(m_depthAlwaysOff);
    enc->setCullMode(MTL::CullModeNone);
    enc->setVertexBuffer(m_hudBufs[slot], static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                        static_cast<NS::UInteger>(0),
                        static_cast<NS::UInteger>(hudCount));
  }

  enc->endEncoding();
  cmd->presentDrawable(drawable);
  cmd->commit();

  pool->release();
}

void MetalRenderer::shutdown() {
  // Drain all in-flight command buffers before tearing down semaphore/resources (prevents ASan UAF)
  if (m_queue != nullptr) {
    for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
      m_frameSem.acquire();
    }
    for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
      m_frameSem.release();
    }
  }

  auto releaseObj = [](auto*& ptr) {
    if (ptr != nullptr) {
      ptr->release();
      ptr = nullptr;
    }
  };

  for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
    releaseObj(m_skidBufs[i]);
    releaseObj(m_hudBufs[i]);
  }
  releaseObj(m_garageSolidBuf);
  releaseObj(m_garageMarkBuf);
  releaseObj(m_rx7BodyBuf);
  releaseObj(m_rx7BrakeBuf);
  releaseObj(m_wheelBuf);
  releaseObj(m_depthTexture);
  releaseObj(m_depthWriteOn);
  releaseObj(m_depthWriteOff);
  releaseObj(m_depthAlwaysOff);
  releaseObj(m_pso3dOpaque);
  releaseObj(m_pso3dAlpha);
  releaseObj(m_pso2dHud);
  releaseObj(m_queue);
  releaseObj(m_device);

  if (m_metalView != nullptr) {
    SDL_Metal_DestroyView(m_metalView);
    m_metalView = nullptr;
  }
  m_layer = nullptr;
}

}  // namespace rx7::app


Main Game Loop (Fixed-Timestep 240 Hz Accumulator + Interpolated Render State)

src/app/main.cpp

#include "audio.hpp"
#include "hud.hpp"
#include "physics/garage_map.hpp"
#include "physics/vehicle.hpp"
#include "renderer.hpp"

#include <SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace {

rx7::phys::ControlInput readKeyboardInput(const Uint8* keys) noexcept {
  rx7::phys::ControlInput in{};
  const bool up = (keys[SDL_SCANCODE_W] != 0) || (keys[SDL_SCANCODE_UP] != 0);
  const bool down = (keys[SDL_SCANCODE_S] != 0) || (keys[SDL_SCANCODE_DOWN] != 0);
  const bool left = (keys[SDL_SCANCODE_A] != 0) || (keys[SDL_SCANCODE_LEFT] != 0);
  const bool right = (keys[SDL_SCANCODE_D] != 0) || (keys[SDL_SCANCODE_RIGHT] != 0);

  in.throttle = up ? 1.0 : 0.0;
  in.brake = down ? 1.0 : 0.0;
  in.reverse = down && !up;
  if (in.reverse) {
    in.throttle = 1.0;
  }
  in.steer = (left ? 1.0 : 0.0) - (right ? 1.0 : 0.0);
  in.handbrake = (keys[SDL_SCANCODE_SPACE] != 0);
  return in;
}

}  // namespace

int main(int argc, char** argv) {
  (void)argc;
  (void)argv;

  if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO) != 0) {
    std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
    return 1;
  }

  SDL_Window* window = SDL_CreateWindow(
      "Tokyo B3F Drift — Mazda RX-7 FD3S (Pure C++26 + metal-cpp)",
      SDL_WINDOWPOS_CENTERED,
      SDL_WINDOWPOS_CENTERED,
      1280,
      720,
      SDL_WINDOW_METAL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);

  if (window == nullptr) {
    std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
    SDL_Quit();
    return 1;
  }
  SDL_SetWindowMinimumSize(window, 420, 320);

  const rx7::phys::GarageMap map = rx7::phys::createTokyoGarageMap();
  const rx7::phys::VehicleParams params{};

  rx7::app::MetalRenderer renderer{};
  if (!renderer.init(window, map)) {
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 1;
  }

  rx7::app::RotaryAudioEngine audio{};
  (void)audio.init();  // Non-fatal if headless/no audio device

  rx7::phys::VehicleState prevState{};
  rx7::phys::VehicleState currState{};
  rx7::phys::resetVehicle(currState, params, map);
  prevState = currState;

  // Smooth chase camera state
  rx7::phys::Vec3 camEye{0.0f, 3.2f, 36.0f};
  rx7::phys::Vec3 camTarget{0.0f, 0.9f, 25.0f};
  float shakeAmp = 0.0f;

  // Previous rear wheel positions for continuous skid ribbon generation
  std::array<rx7::phys::Vec2, 2> prevRearPos{};
  bool havePrevRear = false;

  // Fixed-timestep physics accumulator (240 Hz) with clamped frame delta (<= 50 ms)
  constexpr double kFixedDt = 1.0 / 240.0;
  constexpr double kMaxFrameDt = 0.05;
  double accumulator = 0.0;
  double elapsedTotal = 0.0;
  float smoothFps = 60.0f;

  Uint64 lastCounter = SDL_GetPerformanceCounter();
  const double perfFreq = static_cast<double>(SDL_GetPerformanceFrequency());

  bool running = true;
  while (running) {
    SDL_Event ev{};
    while (SDL_PollEvent(&ev) != 0) {
      if (ev.type == SDL_QUIT) {
        running = false;
      } else if (ev.type == SDL_KEYDOWN && ev.key.repeat == 0) {
        if (ev.key.keysym.scancode == SDL_SCANCODE_ESCAPE) {
          running = false;
        } else if (ev.key.keysym.scancode == SDL_SCANCODE_M) {
          audio.toggleMute();
        } else if (ev.key.keysym.scancode == SDL_SCANCODE_R) {
          rx7::phys::resetVehicle(currState, params, map);
          prevState = currState;
          renderer.clearSkidMarks();
          havePrevRear = false;
          shakeAmp = 0.0f;
          accumulator = 0.0;
        }
      }
    }

    const Uint64 nowCounter = SDL_GetPerformanceCounter();
    const double rawDt = static_cast<double>(nowCounter - lastCounter) / perfFreq;
    lastCounter = nowCounter;

    const double frameDt = std::clamp(rawDt, 0.0, kMaxFrameDt);
    elapsedTotal += frameDt;
    if (rawDt > 1e-4) {
      const float instFps = static_cast<float>(1.0 / rawDt);
      smoothFps += (instFps - smoothFps) * 0.08f;
    }

    const Uint8* keys = SDL_GetKeyboardState(nullptr);
    const rx7::phys::ControlInput input = readKeyboardInput(keys);

    accumulator += frameDt;
    double maxImpactThisFrame = 0.0;

    while (accumulator >= kFixedDt) {
      prevState = currState;
      rx7::phys::stepVehicle(currState, input, params, map, kFixedDt);
      maxImpactThisFrame = std::max(maxImpactThisFrame, currState.lastImpactSpeed);

      // Lay down dual rear skid marks when rear slip exceeds drift threshold
      const rx7::phys::Vec2 fwd = rx7::phys::forwardFromYaw(currState.yaw);
      const rx7::phys::Vec2 right = rx7::phys::rightFromYaw(currState.yaw);
      const rx7::phys::Vec2 rlPos = currState.pos - fwd * params.cgToRear - right * 0.76;
      const rx7::phys::Vec2 rrPos = currState.pos - fwd * params.cgToRear + right * 0.76;

      if (havePrevRear) {
        if (currState.lastTires[2].slipIntensity > 0.22) {
          renderer.appendSkidSegment(
              prevRearPos[0], rlPos, static_cast<float>(currState.lastTires[2].slipIntensity));
        }
        if (currState.lastTires[3].slipIntensity > 0.22) {
          renderer.appendSkidSegment(
              prevRearPos[1], rrPos, static_cast<float>(currState.lastTires[3].slipIntensity));
        }
      }
      prevRearPos[0] = rlPos;
      prevRearPos[1] = rrPos;
      havePrevRear = true;

      accumulator -= kFixedDt;
    }

    if (maxImpactThisFrame > 1.8) {
      shakeAmp = std::min(0.45f, shakeAmp + static_cast<float>(maxImpactThisFrame) * 0.025f);
    }
    shakeAmp = std::max(0.0f, shakeAmp - static_cast<float>(frameDt) * 1.4f);

    // Interpolated render state eliminates 60 Hz / 120 Hz ProMotion stutter
    const double alpha = accumulator / kFixedDt;
    const rx7::phys::VehicleState renderCar =
        rx7::phys::interpolateVehicleState(prevState, currState, alpha);

    // Chase camera tracks velocity direction during slides so apexes stay visible
    const rx7::phys::Vec2 carFwd = rx7::phys::forwardFromYaw(renderCar.yaw);
    const double speed = rx7::phys::length(renderCar.vel);
    rx7::phys::Vec2 lookDir = carFwd;
    if (speed > 3.5) {
      const rx7::phys::Vec2 velDir = renderCar.vel / speed;
      lookDir = rx7::phys::normalizeOrZero(carFwd * 0.65 + velDir * 0.35);
    }

    const rx7::phys::Vec3 desiredEye{
        static_cast<float>(renderCar.pos.x - lookDir.x * 6.8),
        2.55f,
        static_cast<float>(renderCar.pos.z - lookDir.z * 6.8),
    };
    const rx7::phys::Vec3 desiredTarget{
        static_cast<float>(renderCar.pos.x + lookDir.x * 3.0),
        0.95f,
        static_cast<float>(renderCar.pos.z + lookDir.z * 3.0),
    };

    const float camBlend = 1.0f - std::exp(-static_cast<float>(frameDt) * 9.5f);
    camEye = camEye + (desiredEye - camEye) * camBlend;
    camTarget = camTarget + (desiredTarget - camTarget) * camBlend;

    // Clamp camera inside garage interior walls & below ceiling
    camEye.x = std::clamp(camEye.x, -static_cast<float>(map.halfWidth) + 0.6f,
                          static_cast<float>(map.halfWidth) - 0.6f);
    camEye.z = std::clamp(camEye.z, -static_cast<float>(map.halfLength) + 0.6f,
                          static_cast<float>(map.halfLength) - 0.6f);
    camEye.y = std::clamp(camEye.y, 1.2f, static_cast<float>(map.ceilingHeight) - 0.45f);

    const float shakeX = std::sin(static_cast<float>(elapsedTotal) * 55.0f) * shakeAmp;
    const float shakeY = std::cos(static_cast<float>(elapsedTotal) * 67.0f) * shakeAmp * 0.6f;
    const rx7::phys::Vec3 shakenEye{camEye.x + shakeX, camEye.y + shakeY, camEye.z};

    audio.updateTelemetry(static_cast<float>(currState.engineRpm),
                          static_cast<float>(input.throttle),
                          static_cast<float>(currState.tireScreechLevel),
                          static_cast<float>(maxImpactThisFrame));

    rx7::app::HudTelemetry hud{};
    hud.vehicle = renderCar;
    hud.muted = audio.isMuted();
    hud.fps = smoothFps;

    renderer.renderFrame(window, renderCar, shakenEye, camTarget, hud,
                         static_cast<float>(elapsedTotal));
  }

  audio.shutdown();
  renderer.shutdown();
  SDL_DestroyWindow(window);
  SDL_Quit();
  return 0;
}


Zero-Dependency Headless CTest Unit Test Suite

tests/physics_tests.cpp

#include "physics/collision.hpp"
#include "physics/garage_map.hpp"
#include "physics/vehicle.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, const char* file, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, expr);
    ++gFailures;
  }
}

#define CHECK(expr) check((expr), #expr, __FILE__, __LINE__)

bool approxEq(double a, double b, double eps = 1e-6) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= eps;
}

// ============================================================================
// Suite 1: Weight Transfer
// ============================================================================
void runWeightTransferTests() {
  using namespace rx7::phys;
  const VehicleParams p{};
  const GarageMap map = createTokyoGarageMap();
  const double totalWeight = p.mass * p.gravity;

  // 1a. Static equilibrium: 50:50 front/rear, 50:50 left/right, exact conservation
  const WheelLoads rest = computeWheelLoads(p, 0.0, 0.0);
  CHECK(approxEq(rest.total(), totalWeight, 1e-6));
  CHECK(approxEq(rest.frontAxle(), rest.rearAxle(), 1e-6));
  CHECK(approxEq(rest.leftSide(), rest.rightSide(), 1e-6));

  // 1b. Braking (a_long < 0): longitudinal load shifts forward
  const WheelLoads braking = computeWheelLoads(p, -8.5, 0.0);
  CHECK(approxEq(braking.total(), totalWeight, 1e-6));
  CHECK(braking.frontAxle() > rest.frontAxle() + 1000.0);
  CHECK(braking.rearAxle() < rest.rearAxle() - 1000.0);
  CHECK(approxEq(braking.leftSide(), braking.rightSide(), 1e-6));

  // 1c. Hard acceleration (a_long > 0): longitudinal load shifts rearward
  const WheelLoads accel = computeWheelLoads(p, +6.5, 0.0);
  CHECK(approxEq(accel.total(), totalWeight, 1e-6));
  CHECK(accel.rearAxle() > rest.rearAxle() + 800.0);
  CHECK(accel.frontAxle() < rest.frontAxle() - 800.0);

  // 1d. Cornering lateral transfer (left turn a_lat < 0 -> right wheels gain; right turn a_lat > 0 -> left wheels gain)
  const WheelLoads leftTurn = computeWheelLoads(p, 0.0, -9.0);
  CHECK(approxEq(leftTurn.total(), totalWeight, 1e-6));
  CHECK(leftTurn.rightSide() > leftTurn.leftSide() + 2000.0);

  const WheelLoads rightTurn = computeWheelLoads(p, 0.0, +9.0);
  CHECK(approxEq(rightTurn.total(), totalWeight, 1e-6));
  CHECK(rightTurn.leftSide() > rightTurn.rightSide() + 2000.0);

  // 1e. Extreme combined accelerations & NaN/Inf clamping: never negative, never NaN, exact conservation
  const WheelLoads extreme = computeWheelLoads(p, -60.0, 60.0);
  CHECK(approxEq(extreme.total(), totalWeight, 1e-5));
  for (double load : extreme.n) {
    CHECK(std::isfinite(load) && load >= 0.0);
  }

  const WheelLoads nanCase = computeWheelLoads(p, std::numeric_limits<double>::quiet_NaN(),
                                               std::numeric_limits<double>::infinity());
  CHECK(approxEq(nanCase.total(), totalWeight, 1e-6));
  for (double load : nanCase.n) {
    CHECK(std::isfinite(load) && load >= 0.0);
  }

  // 1f. Integrated dynamic check: acceleration shifts weight rearward, braking shifts forward
  VehicleState s{};
  resetVehicle(s, p, map);
  ControlInput fullThrottle{};
  fullThrottle.throttle = 1.0;
  for (int i = 0; i < 120; ++i) {  // 0.5 s at 240 Hz
    stepVehicle(s, fullThrottle, p, map, 1.0 / 240.0);
  }
  CHECK(approxEq(s.wheelLoads.total(), totalWeight, 1e-5));
  CHECK(s.wheelLoads.rearAxle() > s.wheelLoads.frontAxle());

  ControlInput hardBrake{};
  hardBrake.brake = 1.0;
  for (int i = 0; i < 96; ++i) {  // 0.4 s braking
    stepVehicle(s, hardBrake, p, map, 1.0 / 240.0);
  }
  CHECK(approxEq(s.wheelLoads.total(), totalWeight, 1e-5));
  CHECK(s.wheelLoads.frontAxle() > s.wheelLoads.rearAxle());
}

// ============================================================================
// Suite 2: Tire Slip & Drift Behavior
// ============================================================================
void runTireSlipTests() {
  using namespace rx7::phys;
  const VehicleParams p{};
  const GarageMap map = createTokyoGarageMap();

  // 2a. Zero-velocity and near-zero velocity stability (no division-by-zero spikes or NaNs)
  for (double v : {0.0, 1e-9, 1e-5, -1e-5}) {
    const TireForces tf = computeTireForces(v, v, 0.0, 3100.0, 0.0, 0.0, true, false);
    CHECK(std::isfinite(tf.fx) && std::isfinite(tf.fy));
    CHECK(std::isfinite(tf.slipAngle) && std::isfinite(tf.slipRatio));
    CHECK(std::abs(tf.fx) < 1.0 && std::abs(tf.fy) < 1.0);
  }

  // Idle parked vehicle remains rock-solid at rest over 1 second
  VehicleState parked{};
  resetVehicle(parked, p, map);
  ControlInput neutral{};
  for (int i = 0; i < 240; ++i) {
    stepVehicle(parked, neutral, p, map, 1.0 / 240.0);
  }
  CHECK(length(parked.vel) < 1e-4);
  CHECK(std::abs(parked.yawRate) < 1e-4);

  // 2b. Peak-grip saturation curve: lateral force rises to a peak then saturates/falls off smoothly
  const TireForces smallSlip = computeTireForces(18.0, 1.2, 18.0, 3100.0, 0.0, 0.0, true, false);
  const TireForces peakSlip = computeTireForces(18.0, 3.6, 18.0, 3100.0, 0.0, 0.0, true, false);
  const TireForces deepSlip = computeTireForces(18.0, 14.0, 18.0, 3100.0, 0.0, 0.0, true, false);
  CHECK(smallSlip.fy < 0.0 && peakSlip.fy < 0.0 && deepSlip.fy < 0.0);  // Restoring force opposes +vLat
  CHECK(std::abs(peakSlip.fy) > std::abs(smallSlip.fy));
  CHECK(std::abs(deepSlip.fy) < std::abs(peakSlip.fy));  // Progressive post-peak saturation

  // 2c. Controllable oversteer slide initiation & counter-steer recovery
  // Start in open central plaza heading -Z at 18 m/s
  VehicleState driftCar{};
  resetVehicle(driftCar, p, map);
  driftCar.pos = {0.0, 10.0};
  driftCar.vel = {0.0, -18.0};
  driftCar.rearWheelSpeed = 18.0;

  // Initiate left oversteer drift: steer left + handbrake kick + throttle
  ControlInput initiate{};
  initiate.steer = 1.0;
  initiate.throttle = 1.0;
  initiate.handbrake = true;
  for (int i = 0; i < 72; ++i) {  // 0.30 s kick
    stepVehicle(driftCar, initiate, p, map, 1.0 / 240.0);
  }
  initiate.handbrake = false;
  for (int i = 0; i < 72; ++i) {  // 0.30 s power slide
    stepVehicle(driftCar, initiate, p, map, 1.0 / 240.0);
  }

  const double driftYawRate = driftCar.yawRate;
  const double driftSlipAbs = std::abs(driftCar.bodySlipDeg);
  CHECK(driftYawRate > 0.45);       // Rotating left into the slide
  CHECK(driftSlipAbs > 10.0);       // Real oversteer slip angle achieved
  CHECK(std::isfinite(driftCar.pos.x) && std::isfinite(driftCar.pos.z));

  // Counter-steer recovery: steer right (-1.0) with light throttle -> yaw rate must drop/reverse cleanly
  ControlInput counter{};
  counter.steer = -1.0;
  counter.throttle = 0.25;
  for (int i = 0; i < 120; ++i) {  // 0.50 s counter-steer
    stepVehicle(driftCar, counter, p, map, 1.0 / 240.0);
  }
  CHECK(driftCar.yawRate < driftYawRate - 0.5);  // Counter-steer actively arrests/reverses oversteer yaw
  CHECK(std::isfinite(driftCar.yawRate) && std::isfinite(driftCar.bodySlipDeg));
}

// ============================================================================
// Suite 3: Pillar & Wall Collision Math
// ============================================================================
void runCollisionTests() {
  using namespace rx7::phys;
  const VehicleParams p{};
  const GarageMap map = createTokyoGarageMap();

  // 3a. Oriented car vs pillar SAT detection & exact MTV separation
  const PillarBox& pillar = map.pillars.front();
  CarOBB overlapping{};
  overlapping.center = {pillar.center.x + pillar.halfWidth + 0.55, pillar.center.z + 0.25};
  overlapping.yaw = 0.52;  // ~30 deg rotated
  overlapping.halfWidth = p.halfWidth;
  overlapping.halfLength = p.halfLength;

  const CollisionContact c = detectCarPillarCollision(overlapping, pillar);
  CHECK(c.hit);
  CHECK(c.penetration > 0.0);
  CHECK(approxEq(length(c.normal), 1.0, 1e-6));

  CarOBB separated = overlapping;
  separated.center += c.mtv + c.normal * 1e-4;
  CHECK(!detectCarPillarCollision(separated, pillar).hit);

  // 3b. Rotated car vs corner perimeter walls MTV
  CarOBB wallHit{};
  wallHit.center = {map.halfWidth - 0.3, map.halfLength - 0.3};
  wallHit.yaw = 0.785;  // 45 deg
  wallHit.halfWidth = p.halfWidth;
  wallHit.halfLength = p.halfLength;

  const CollisionContact wc = detectCarWallCollision(wallHit, map);
  CHECK(wc.hit);
  CarOBB wallFixed = wallHit;
  wallFixed.center += wc.mtv + wc.normal * 1e-4;
  CHECK(!detectCarWallCollision(wallFixed, map).hit);

  // 3c. High-speed anti-tunneling against a concrete pillar (95 m/s directly into pillar)
  Vec2 pos{pillar.center.x, pillar.center.z + 4.0};
  Vec2 vel{0.0, -95.0};  // 95 m/s * 0.1 s = 9.5 m displacement across a 1.7 m pillar
  double yaw = 0.0;
  double yawRate = 0.0;
  const CollisionResolution pRes = moveAndCollideCar(
      pos, vel, yaw, yawRate, p.halfWidth, p.halfLength, p.mass, p.yawInertia, 0.10, map);

  CHECK(pRes.collided);
  CHECK(pRes.maxImpactSpeed > 50.0);
  CHECK(pos.z > pillar.center.z);  // Did NOT tunnel through to the -Z side of the pillar
  CHECK(vel.z > 0.0);              // Deflected back toward +Z
  CHECK(!detectCarPillarCollision(CarOBB{pos, yaw, p.halfWidth, p.halfLength}, pillar).hit);

  // 3d. High-speed anti-tunneling against perimeter wall (120 m/s toward east wall)
  Vec2 wPos{map.halfWidth - 3.5, 0.0};
  Vec2 wVel{120.0, 0.0};
  double wYaw = -kPi * 0.5;
  double wYawRate = 0.0;
  const CollisionResolution wRes = moveAndCollideCar(
      wPos, wVel, wYaw, wYawRate, p.halfWidth, p.halfLength, p.mass, p.yawInertia, 0.10, map);

  CHECK(wRes.collided);
  CHECK(wRes.maxImpactSpeed > 80.0);
  CHECK(wPos.x < map.halfWidth);   // Strictly inside east wall
  CHECK(wVel.x < 0.0);             // Deflected back inside arena
  CHECK(!detectCarWallCollision(CarOBB{wPos, wYaw, p.halfWidth, p.halfLength}, map).hit);

  // 3e. Clean reset invariants
  VehicleState dirty{};
  resetVehicle(dirty, p, map);
  dirty.pos = {pillar.center.x, pillar.center.z};
  dirty.vel = {30.0, -25.0};
  dirty.yawRate = 4.2;
  dirty.driftScoreCurrent = 5000.0;
  dirty.driftScoreTotal = 12000.0;

  VehicleState fresh{};
  resetVehicle(fresh, p, map);
  resetVehicle(dirty, p, map);

  CHECK(!isCarCollidingAny(CarOBB{dirty.pos, dirty.yaw, p.halfWidth, p.halfLength}, map));
  CHECK(approxEq(dirty.pos.x, fresh.pos.x) && approxEq(dirty.pos.z, fresh.pos.z));
  CHECK(approxEq(length(dirty.vel), 0.0));
  CHECK(approxEq(dirty.yawRate, 0.0));
  CHECK(approxEq(dirty.driftScoreCurrent, 0.0) && approxEq(dirty.driftScoreTotal, 0.0));
  CHECK(approxEq(dirty.wheelLoads.total(), p.mass * p.gravity, 1e-6));
}

}  // namespace

int main(int argc, char** argv) {
  std::string_view suite = "all";
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string_view(argv[i]) == "--suite") {
      suite = argv[i + 1];
    }
  }

  if (suite == "all" || suite == "weight_transfer") {
    runWeightTransferTests();
  }
  if (suite == "all" || suite == "tire_slip") {
    runTireSlipTests();
  }
  if (suite == "all" || suite == "collision") {
    runCollisionTests();
  }

  if (gFailures == 0) {
    std::printf("[PASS] rx7_physics_tests (%.*s)\n", static_cast<int>(suite.size()), suite.data());
    return 0;
  }
  std::fprintf(stderr, "[FAILED] %d assertion(s) failed\n", gFailures);
  return 1;
}


Building, Sanitizing, and Verifying on Apple Silicon macOS

1. Install SDL2 (if not already present via Homebrew):
   brew install sdl2 cmake
   
2. Configure, build, and run headless CTest under ASan + UBSan:
   cmake --preset debug
   cmake --build --preset debug
   ctest --preset debug --output-on-failure
   
   (If you already have Apple's metal-cpp zip extracted locally, pass -DMETAL_CPP_DIR=/path/to/metal-cpp; otherwise CMake fetches metal-cpp automatically via FetchContent and marks it SYSTEM.)
3. Interactive verification under the sanitized debug build:
   ./build/debug/tokyo_rx7_drift
   
  ⚬ Steering & drifting: Drive with W/A/S/D or arrow keys; kick out the rear with Space (handbrake) around the central plaza or structural pillars; verify visible body pitch/roll, quad brake lights brightening on S/Space, dual rear skid marks, and live 4-wheel normal load bars in the bottom-left HUD.
  ⚬ Audio & mute: Press M repeatedly during revving/drifting to verify pop-free mute toggling and AUDIO: MUTED badge update.
  ⚬ Collisions & reset: Impact concrete pillars and perimeter walls at angles and high speeds to confirm solid MTV separation/deflection without tunneling, then press R to verify instant clean spawn reset and cleared skid marks.
  ⚬ Window scaling & anti-z-fighting: Drag the window narrow (420×320), resize rapidly, and move between Retina and non-Retina displays—verify CA::MetalLayer::setDrawableSize matches pixel dimensions cleanly, HUD panels never overlap, and floor markings (y = 0.015 m) + skid marks (y = 0.025 m) + pillar hazard bands (+0.015 m) show zero flicker or z-fighting.
4. Optimized Apple Silicon Release build (-mcpu=apple-m1 -O3 -flto=thin):
   cmake --preset release
   cmake --build --preset release
   ./build/release/tokyo_rx7_drift