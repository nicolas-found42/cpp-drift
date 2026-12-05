cmake_minimum_required(VERSION 3.25)

# Set these before project() so the compiler checks also target Apple Silicon.
if(CMAKE_HOST_APPLE)
    if(NOT DEFINED CMAKE_OSX_ARCHITECTURES)
        set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "Target CPU architecture")
    endif()
    if(NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET)
        set(CMAKE_OSX_DEPLOYMENT_TARGET 13.0 CACHE STRING "Minimum macOS version")
    endif()
endif()

# The explicit feature probe below handles C++26 even when this CMake version's
# compiler table predates it. Avoid requesting the mode during project() itself.
set(CMAKE_CXX_STANDARD "")
project(TokyoDrift VERSION 1.0.0 LANGUAGES CXX)

include(cmake/RequireCxx26.cmake)
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(DRIFT_BUILD_GAME "Build the macOS SDL2/Metal executable" ${APPLE})
option(DRIFT_BUILD_TESTS "Build the dependency-free headless tests" ON)
option(DRIFT_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(DRIFT_USE_SYSTEM_SDL2 "Use an installed static SDL2 instead of fetching" OFF)
option(DRIFT_THIN_LTO "Use ThinLTO for Apple release builds" ON)
set(DRIFT_APPLE_CPU apple-m1 CACHE STRING "Apple Silicon release optimization CPU")
set(METAL_CPP_ROOT "" CACHE PATH "Directory containing Metal/Metal.hpp")

add_library(drift_options INTERFACE)
target_compile_options(drift_options INTERFACE
    -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror
    "$<$<CONFIG:Release>:-O3>"
    "$<$<CONFIG:Debug>:-O1;-g;-fno-omit-frame-pointer>")

if(DRIFT_SANITIZERS)
    target_compile_options(drift_options INTERFACE
        -O1 -g -fno-omit-frame-pointer
        -fsanitize=address,undefined -fno-sanitize-recover=all)
    target_link_options(drift_options INTERFACE
        -O1 -g -fno-omit-frame-pointer
        -fsanitize=address,undefined -fno-sanitize-recover=all)
endif()

if(APPLE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "The native Metal executable requires a C++26-capable Clang toolchain.")
    endif()
    if(NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
        message(FATAL_ERROR "This project targets arm64 only. Set CMAKE_OSX_ARCHITECTURES=arm64.")
    endif()
    target_compile_options(drift_options INTERFACE "$<$<CONFIG:Release>:-mcpu=${DRIFT_APPLE_CPU}>")
    if(DRIFT_THIN_LTO)
        target_compile_options(drift_options INTERFACE "$<$<CONFIG:Release>:-flto=thin>")
        target_link_options(drift_options INTERFACE "$<$<CONFIG:Release>:-flto=thin>")
    endif()
endif()

# This target has no third-party includes, platform libraries, or window server use.
add_library(drift_physics STATIC src/physics.cpp)
target_include_directories(drift_physics PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(drift_physics PRIVATE drift_options)

if(DRIFT_BUILD_GAME)
    if(NOT APPLE)
        message(FATAL_ERROR "The game requires macOS Metal. Use DRIFT_BUILD_GAME=OFF for headless tests.")
    endif()
    include(cmake/NativeDependencies.cmake)
    add_executable(tokyo_drift
        src/main.cpp
        src/audio.cpp
        src/synth.cpp
        src/renderer.cpp
        src/geometry.cpp
        src/metal_implementation.cpp)
    set_target_properties(tokyo_drift PROPERTIES OUTPUT_NAME tokyo-drift)
    target_compile_definitions(tokyo_drift PRIVATE SDL_MAIN_HANDLED)
    # metal-cpp declares block pointer signatures. No game source uses blocks or
    # Objective-C++; this enables parsing those SYSTEM header declarations.
    target_compile_options(tokyo_drift PRIVATE -fblocks)
    target_link_libraries(tokyo_drift PRIVATE
        drift_physics drift_options drift_sdl2 drift_metal_cpp
        "-framework Metal" "-framework QuartzCore" "-framework Foundation")
    install(TARGETS tokyo_drift RUNTIME DESTINATION bin)
endif()

if(DRIFT_BUILD_TESTS)
    enable_testing()
    add_executable(drift_tests tests/physics_tests.cpp)
    target_link_libraries(drift_tests PRIVATE drift_physics drift_options)
    foreach(test_name IN ITEMS
        loads_static loads_longitudinal loads_lateral loads_extreme
        tire_slip tire_zero tire_low_speed tire_saturation
        pillar_detection pillar_mtv wall_contacts camera_clearance
        collision_pillar_fast collision_wall_fast collision_deflection
        acceleration_braking drift_recovery reset_invariants
        fixed_cadence interpolation stalled_frames deterministic_replay)
        add_test(NAME "physics.${test_name}" COMMAND drift_tests "${test_name}")
        set_tests_properties("physics.${test_name}" PROPERTIES TIMEOUT 30)
    endforeach()
    add_executable(drift_audio_tests tests/synth_tests.cpp src/synth.cpp)
    target_include_directories(drift_audio_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(drift_audio_tests PRIVATE drift_options)
    add_test(NAME audio.synthesis COMMAND drift_audio_tests)
    set_tests_properties(audio.synthesis PROPERTIES TIMEOUT 30)
    add_executable(drift_geometry_tests tests/geometry_tests.cpp src/geometry.cpp)
    target_include_directories(drift_geometry_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(drift_geometry_tests PRIVATE drift_physics drift_options)
    add_test(NAME presentation.geometry COMMAND drift_geometry_tests)
    set_tests_properties(presentation.geometry PROPERTIES TIMEOUT 30)
endif()

message(STATUS "C++26 mode: ${DRIFT_CXX26_FLAG} (required; extensions disabled)")
message(STATUS "Native game: ${DRIFT_BUILD_GAME}; headless tests: ${DRIFT_BUILD_TESTS}; sanitizers: ${DRIFT_SANITIZERS}")
