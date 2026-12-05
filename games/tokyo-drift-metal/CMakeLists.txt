cmake_minimum_required(VERSION 3.28)

# Set the single architecture before compiler identification on a Mac. The
# headless library is also buildable on Linux; it never fetches Apple/SDL files.
if(CMAKE_HOST_APPLE AND NOT DEFINED CMAKE_OSX_ARCHITECTURES)
    set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "Apple Silicon target architecture")
endif()
if(CMAKE_HOST_APPLE AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET 13.0 CACHE STRING "Minimum supported macOS")
endif()

project(TokyoRotary VERSION 1.0.0 LANGUAGES CXX)

include(cmake/Cxx26.cmake)
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# No C++ modules are used. Avoid introducing a clang-scan-deps requirement on
# Apple toolchains just because the language mode is newer than C++20.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(DRIFT_BUILD_GAME "Build the SDL2/Metal Apple Silicon game" ${APPLE})
option(DRIFT_FETCH_DEPENDENCIES "Download pinned build-time dependencies if absent" ON)
option(DRIFT_USE_SYSTEM_SDL2 "Use a preinstalled static SDL2 instead of the pinned source" OFF)
set(DRIFT_APPLE_CPU apple-m1 CACHE STRING "Apple CPU optimization target for Release")
set(METAL_CPP_ROOT "" CACHE PATH "Directory containing Metal/Metal.hpp, Foundation and QuartzCore")

function(drift_target_options target_name)
    set_target_properties(${target_name} PROPERTIES
        CXX_STANDARD 26
        CXX_STANDARD_REQUIRED YES
        CXX_EXTENSIONS NO)
    target_compile_options(${target_name} PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror
        # No fast math: the fixed-step simulation depends on finite-value checks.
        -ffp-contract=off
        "$<$<CONFIG:Debug>:-O1;-g;-fno-omit-frame-pointer;-fsanitize=address,undefined;-fno-sanitize-recover=all>"
        "$<$<CONFIG:Release>:-O3>")
    target_link_options(${target_name} PRIVATE
        "$<$<CONFIG:Debug>:-O1;-g;-fno-omit-frame-pointer;-fsanitize=address,undefined;-fno-sanitize-recover=all>"
        "$<$<CONFIG:Release>:-O3>")
    if(APPLE)
        target_compile_options(${target_name} PRIVATE
            "$<$<CONFIG:Release>:-mcpu=${DRIFT_APPLE_CPU};-flto=thin>")
        target_link_options(${target_name} PRIVATE
            "$<$<CONFIG:Release>:-mcpu=${DRIFT_APPLE_CPU};-flto=thin>")
    endif()
endfunction()

add_library(drift_physics STATIC src/physics.cpp)
target_include_directories(drift_physics PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
drift_target_options(drift_physics)

enable_testing()
add_executable(drift_tests tests/physics_tests.cpp)
target_link_libraries(drift_tests PRIVATE drift_physics)
drift_target_options(drift_tests)
foreach(group IN ITEMS weight tire collision determinism)
    add_test(NAME ${group} COMMAND drift_tests ${group})
    set_tests_properties(${group} PROPERTIES TIMEOUT 45 LABELS "headless;physics;${group}")
endforeach()

add_executable(drift_presentation_tests
    tests/presentation_tests.cpp
    src/synth.cpp
    src/render_geometry.cpp)
target_include_directories(drift_presentation_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(drift_presentation_tests PRIVATE drift_physics)
drift_target_options(drift_presentation_tests)
add_test(NAME presentation COMMAND drift_presentation_tests)
set_tests_properties(presentation PROPERTIES TIMEOUT 45 LABELS "headless;presentation")

if(DRIFT_BUILD_GAME)
    if(NOT APPLE)
        message(FATAL_ERROR "The Metal game requires macOS. Use -DDRIFT_BUILD_GAME=OFF for headless C++26 tests.")
    endif()
    if(NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
        message(FATAL_ERROR "This project targets Apple Silicon: set CMAKE_OSX_ARCHITECTURES=arm64.")
    endif()
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "The macOS Metal target requires AppleClang or upstream Clang.")
    endif()

    include(cmake/Dependencies.cmake)
    add_executable(tokyo_drift MACOSX_BUNDLE
        src/main.cpp
        src/audio.cpp
        src/synth.cpp
        src/renderer.cpp
        src/render_geometry.cpp
        src/metal_implementation.cpp)
    target_include_directories(tokyo_drift PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(tokyo_drift PRIVATE SDL_MAIN_HANDLED)
    # Apple's C++ headers declare the platform block ABI. This is still a C++
    # translation unit, never Objective-C++ and never ARC-managed game code.
    target_compile_options(tokyo_drift PRIVATE -fblocks)
    target_link_libraries(tokyo_drift PRIVATE
        drift_physics
        drift_sdl2
        drift_metal_cpp
        "-framework Metal"
        "-framework QuartzCore"
        "-framework Foundation")
    drift_target_options(tokyo_drift)
    set_target_properties(tokyo_drift PROPERTIES
        MACOSX_BUNDLE_BUNDLE_NAME "Tokyo Rotary"
        MACOSX_BUNDLE_GUI_IDENTIFIER "com.tokyorotary.garage"
        MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}"
        MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}"
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Info.plist.in")

    install(TARGETS tokyo_drift BUNDLE DESTINATION . RUNTIME DESTINATION bin)
    message(STATUS "Game output: ${CMAKE_CURRENT_BINARY_DIR}/tokyo_drift.app/Contents/MacOS/tokyo_drift")
else()
    message(STATUS "Headless mode: no SDL2, Metal, frameworks, or window server required")
endif()
