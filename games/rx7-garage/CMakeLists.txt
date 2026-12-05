cmake_minimum_required(VERSION 3.26)

if(CMAKE_HOST_APPLE)
  set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "Apple Silicon target architecture")
  set(CMAKE_OSX_DEPLOYMENT_TARGET 13.0 CACHE STRING "Minimum supported macOS")
endif()

project(rx7_garage VERSION 1.0 LANGUAGES CXX)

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

add_library(drift_sim STATIC
  src/sim/vehicle.cpp
  src/sim/garage.cpp)
target_include_directories(drift_sim PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(drift_sim PRIVATE rx7_warnings)

if(BUILD_TESTING)
  foreach(suite IN ITEMS weight_transfer tires collision)
    add_executable(test_${suite} tests/test_${suite}.cpp)
    target_link_libraries(test_${suite} PRIVATE drift_sim rx7_warnings)
    add_test(NAME ${suite} COMMAND test_${suite})
  endforeach()
endif()

if(DRIFT_BUILD_GAME)
  if(NOT APPLE OR NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    message(FATAL_ERROR "The game requires Apple Silicon macOS. Set DRIFT_BUILD_GAME=OFF for headless tests.")
  endif()
  include(cmake/NativeDependencies.cmake)
  add_executable(rx7_garage
    src/game/main.cpp
    src/game/metal_impl.cpp
    src/game/renderer.cpp
    src/game/meshgen.cpp
    src/game/audio.cpp)
  target_compile_options(rx7_garage PRIVATE -fblocks)
  target_link_libraries(rx7_garage PRIVATE
    drift_sim rx7_warnings drift_sdl2 drift_metal_cpp
    "-framework Metal" "-framework QuartzCore" "-framework Foundation")
endif()
