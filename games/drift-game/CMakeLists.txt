cmake_minimum_required(VERSION 3.16)
project(TokyoRX7Drift LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(DRIFT_BUILD_GAME "Build the Raylib game" ON)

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

if(DRIFT_BUILD_GAME)
    include(FetchContent)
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
endif()

# Automated headless test suite (physics, collisions, restart, HUD scaling, z-layers, audio)
enable_testing()
add_executable(rx7_drift_tests tests/test_suite.cpp)
target_link_libraries(rx7_drift_tests PRIVATE rx7_core)
add_test(NAME RX7DriftTests COMMAND rx7_drift_tests)

