cmake_minimum_required(VERSION 3.26)

if(CMAKE_HOST_APPLE)
  set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "Apple Silicon target architecture")
  set(CMAKE_OSX_DEPLOYMENT_TARGET 13.0 CACHE STRING "Minimum supported macOS")
endif()

project(tokyo_rx7_drift VERSION 1.0 LANGUAGES CXX)

include(cmake/Cxx26.cmake)
include(CTest)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

option(DRIFT_BUILD_GAME "Build the Apple Silicon SDL2/Metal game" ${APPLE})
option(DRIFT_FETCH_DEPENDENCIES "Download pinned build dependencies if absent" ON)
option(DRIFT_USE_SYSTEM_SDL2 "Use an installed static SDL2" OFF)
set(METAL_CPP_ROOT "" CACHE PATH "Directory containing Metal/Metal.hpp")

add_library(rx7_warnings INTERFACE)
target_compile_options(rx7_warnings INTERFACE
  -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror)

add_library(rx7_physics STATIC
  src/physics/garage_map.cpp
  src/physics/collision.cpp
  src/physics/vehicle.cpp)
target_include_directories(rx7_physics PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(rx7_physics PRIVATE rx7_warnings)

if(BUILD_TESTING)
  add_executable(rx7_physics_tests tests/physics_tests.cpp)
  target_link_libraries(rx7_physics_tests PRIVATE rx7_physics rx7_warnings)
  add_test(NAME weight_transfer_tests COMMAND rx7_physics_tests --suite weight_transfer)
  add_test(NAME tire_slip_drift_tests COMMAND rx7_physics_tests --suite tire_slip)
  add_test(NAME collision_math_tests COMMAND rx7_physics_tests --suite collision)
endif()

# Support the dependency override documented in the original project.
if(METAL_CPP_DIR AND NOT METAL_CPP_ROOT)
  set(METAL_CPP_ROOT "${METAL_CPP_DIR}")
endif()

if(DRIFT_BUILD_GAME)
  if(NOT APPLE OR NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    message(FATAL_ERROR "The game requires Apple Silicon macOS. Set DRIFT_BUILD_GAME=OFF for headless tests.")
  endif()
  include(cmake/NativeDependencies.cmake)
  add_executable(tokyo_rx7_drift
    src/app/metal_impl.cpp
    src/app/geometry.cpp
    src/app/audio.cpp
    src/app/hud.cpp
    src/app/renderer.cpp
    src/app/main.cpp)
  target_compile_options(tokyo_rx7_drift PRIVATE -fblocks)
  target_link_libraries(tokyo_rx7_drift PRIVATE
    rx7_physics rx7_warnings drift_sdl2 drift_metal_cpp
    "-framework Metal" "-framework QuartzCore" "-framework Foundation" "-framework CoreGraphics")
endif()
