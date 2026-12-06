cmake_minimum_required(VERSION 3.25)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(RX7GarageDrift
    VERSION 1.0.0
    DESCRIPTION "Procedural Mazda RX-7 drifting in a Tokyo parking garage (SDL2 + metal-cpp)"
    LANGUAGES CXX)

include(CheckCXXCompilerFlag)
include(FetchContent)

# ---------------------------------------------------------------------------------------------
# C++26, no extensions. Set *after* project(): if CMake has no C++26 flag for this compiler
# (e.g. AppleClang with CMake < 3.30), requesting it before project() breaks the compiler ABI
# check. Older CMake releases know C++26 for upstream Clang but not for AppleClang, so when no
# flag is known we teach CMake the -std=c++2c spelling the local Clang understands.
# ---------------------------------------------------------------------------------------------
if(NOT CMAKE_CXX26_STANDARD_COMPILE_OPTION)
    # Compile-only probes: sanitizer flags in the debug preset would otherwise make the probe's
    # link step (which lacks the sanitizer runtime) fail and hide a perfectly good flag.
    set(_drift_saved_tc_type ${CMAKE_TRY_COMPILE_TARGET_TYPE})
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    check_cxx_compiler_flag(-std=c++2c DRIFT_HAS_STD_CXX2C)
    check_cxx_compiler_flag(-std=c++26 DRIFT_HAS_STD_CXX26)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE ${_drift_saved_tc_type})
    if(DRIFT_HAS_STD_CXX2C)
        set(CMAKE_CXX26_STANDARD_COMPILE_OPTION "-std=c++2c")
        set(CMAKE_CXX26_EXTENSION_COMPILE_OPTION "-std=gnu++2c")
    elseif(DRIFT_HAS_STD_CXX26)
        set(CMAKE_CXX26_STANDARD_COMPILE_OPTION "-std=c++26")
        set(CMAKE_CXX26_EXTENSION_COMPILE_OPTION "-std=gnu++26")
    else()
        message(FATAL_ERROR "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} does not accept "
                            "-std=c++2c or -std=c++26; a C++26-capable Clang is required.")
    endif()
    message(STATUS "C++26 via fallback flag: ${CMAKE_CXX26_STANDARD_COMPILE_OPTION}")
endif()
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(APPLE)
    set(_drift_default_game ON)
else()
    set(_drift_default_game OFF)
endif()
option(DRIFT_BUILD_GAME  "Build the SDL2 + Metal game executable (macOS only)" ${_drift_default_game})
option(DRIFT_BUILD_TESTS "Build the headless CTest suite" ON)
option(DRIFT_FETCH_SDL2  "Fetch and statically build SDL2 if find_package(SDL2) fails" ON)
set(METAL_CPP_DIR "" CACHE PATH "Directory containing metal-cpp (with Metal/Metal.hpp inside)")

# ---------------------------------------------------------------------------------------------
# Strict warnings for first-party code only. Third-party headers come in as SYSTEM includes.
# ---------------------------------------------------------------------------------------------
set(DRIFT_WARNINGS
    -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror)

function(drift_strict target)
    target_compile_options(${target} PRIVATE ${DRIFT_WARNINGS})
    # Property form (not cxx_std_26 compile features, which older CMake does not list).
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 26 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
endfunction()

# ---------------------------------------------------------------------------------------------
# Headless simulation library: vehicle dynamics, tires, weight transfer, garage collision.
# Zero SDL2 / Metal / window-server dependencies — links nothing but the C++ runtime.
# ---------------------------------------------------------------------------------------------
add_library(drift_physics STATIC
    physics/src/tire.cpp
    physics/src/vehicle.cpp
    physics/src/collision.cpp
    physics/src/garage.cpp
    physics/src/simulation.cpp
    physics/src/timestep.cpp)
target_include_directories(drift_physics PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/physics/include)
drift_strict(drift_physics)

# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------
if(DRIFT_BUILD_TESTS)
    enable_testing()
    add_executable(drift_tests
        tests/test_main.cpp
        tests/test_weight_transfer.cpp
        tests/test_tire.cpp
        tests/test_drift.cpp
        tests/test_collision.cpp
        tests/test_timestep.cpp
        tests/test_meshgen.cpp
        tests/test_hud.cpp
        tests/test_effects.cpp
        tests/test_camera.cpp
        tests/test_audio.cpp
        tests/test_cli.cpp
        game/meshgen.cpp
        game/car_mesh.cpp
        game/hud.cpp
        game/synth.cpp
        game/cli.cpp)
    target_include_directories(drift_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
        ${CMAKE_CURRENT_SOURCE_DIR}/game)
    target_link_libraries(drift_tests PRIVATE drift_physics)
    drift_strict(drift_tests)

    # Tuning bench (not a test): prints handling figures for every engine map and diff preset.
    add_executable(drift_bench tools/drift_bench.cpp)
    target_include_directories(drift_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(drift_bench PRIVATE drift_physics)
    drift_strict(drift_bench)

    # Car exporter (not a test): the procedural RX-7 as a GLB, for tools/glb_scan.py --compare.
    add_executable(car_glb tools/car_glb.cpp game/meshgen.cpp game/car_mesh.cpp)
    target_include_directories(car_glb PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/game)
    target_link_libraries(car_glb PRIVATE drift_physics)
    drift_strict(car_glb)

    foreach(suite IN ITEMS weight_transfer tire_slip drift collision timestep determinism geometry hud effects camera audio cli)
        add_test(NAME ${suite} COMMAND drift_tests ${suite})
        set_tests_properties(${suite} PROPERTIES
            TIMEOUT 120
            ENVIRONMENT "ASAN_OPTIONS=abort_on_error=1:halt_on_error=1:detect_stack_use_after_return=1;UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
    endforeach()

    # The exporter's GLB must open in the scanner and measure what the exporter claims about
    # it: one test writes it, the next reads it back.
    add_test(NAME car_glb COMMAND car_glb ${CMAKE_BINARY_DIR}/rx7drift_car.glb)
    add_test(NAME glb_scan COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/tools/glb_scan.py
        ${CMAKE_BINARY_DIR}/rx7drift_car.glb --brief --check)
    set_tests_properties(glb_scan PROPERTIES DEPENDS car_glb TIMEOUT 300)
endif()

# ---------------------------------------------------------------------------------------------
# Game (macOS / Apple Silicon): SDL2 window + audio, Metal via metal-cpp.
# ---------------------------------------------------------------------------------------------
if(DRIFT_BUILD_GAME)
    if(NOT APPLE)
        message(FATAL_ERROR "DRIFT_BUILD_GAME requires macOS (Metal). Configure with -DDRIFT_BUILD_GAME=OFF.")
    endif()

    # ---- metal-cpp: local path, common install spots, else download ----
    find_path(METAL_CPP_INCLUDE_DIR
        NAMES Metal/Metal.hpp
        HINTS ${METAL_CPP_DIR} $ENV{METAL_CPP_DIR}
        PATHS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/metal-cpp
              /opt/homebrew/include/metal-cpp
              /usr/local/include/metal-cpp
        NO_CMAKE_SYSTEM_PATH)
    if(NOT METAL_CPP_INCLUDE_DIR)
        message(STATUS "metal-cpp not found locally; fetching")
        FetchContent_Declare(metal_cpp
            URL https://developer.apple.com/metal/cpp/files/metal-cpp_macOS15_iOS18.zip
                https://github.com/bkaradzic/metal-cpp/archive/refs/heads/main.zip
            DOWNLOAD_EXTRACT_TIMESTAMP ON)
        FetchContent_MakeAvailable(metal_cpp)  # no CMakeLists.txt inside: populate only
        set(METAL_CPP_INCLUDE_DIR ${metal_cpp_SOURCE_DIR} CACHE PATH "metal-cpp headers" FORCE)
    endif()
    message(STATUS "metal-cpp: ${METAL_CPP_INCLUDE_DIR}")

    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(QUARTZCORE_FRAMEWORK QuartzCore REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)

    add_library(metal_cpp INTERFACE)
    target_include_directories(metal_cpp SYSTEM INTERFACE ${METAL_CPP_INCLUDE_DIR})
    target_link_libraries(metal_cpp INTERFACE
        ${METAL_FRAMEWORK} ${QUARTZCORE_FRAMEWORK} ${FOUNDATION_FRAMEWORK})

    # ---- SDL2 (>= 2.0.14 for SDL_Metal_GetDrawableSize) ----
    find_package(SDL2 2.0.14 CONFIG QUIET)
    if(TARGET SDL2::SDL2)
        set(DRIFT_SDL_TARGET SDL2::SDL2)
    elseif(TARGET SDL2::SDL2-static)
        set(DRIFT_SDL_TARGET SDL2::SDL2-static)
    elseif(DRIFT_FETCH_SDL2)
        message(STATUS "SDL2 not found; fetching SDL 2.30 and building it statically")
        enable_language(C)
        enable_language(OBJC)
        set(SDL_SHARED OFF CACHE BOOL "" FORCE)
        set(SDL_STATIC ON CACHE BOOL "" FORCE)
        set(SDL_TEST OFF CACHE BOOL "" FORCE)
        set(SDL2_DISABLE_SDL2MAIN ON CACHE BOOL "" FORCE)
        FetchContent_Declare(SDL2
            GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
            GIT_TAG release-2.30.9
            GIT_SHALLOW ON
            SYSTEM)
        FetchContent_MakeAvailable(SDL2)
        set(DRIFT_SDL_TARGET SDL2::SDL2-static)
    else()
        message(FATAL_ERROR "SDL2 not found. `brew install sdl2` or enable DRIFT_FETCH_SDL2.")
    endif()

    add_executable(rx7drift
        game/main.cpp
        game/metal_impl.cpp
        game/renderer.cpp
        game/meshgen.cpp
        game/car_mesh.cpp
        game/hud.cpp
        game/synth.cpp
        game/audio.cpp
        game/cli.cpp)
    target_include_directories(rx7drift PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/game)
    # Re-state SDL's include directories as SYSTEM so its headers never trip -Werror.
    get_target_property(_drift_sdl_real ${DRIFT_SDL_TARGET} ALIASED_TARGET)
    if(NOT _drift_sdl_real)
        set(_drift_sdl_real ${DRIFT_SDL_TARGET})
    endif()
    target_include_directories(rx7drift SYSTEM PRIVATE
        $<TARGET_PROPERTY:${_drift_sdl_real},INTERFACE_INCLUDE_DIRECTORIES>)
    target_link_libraries(rx7drift PRIVATE drift_physics metal_cpp ${DRIFT_SDL_TARGET})
    drift_strict(rx7drift)
    set_target_properties(rx7drift PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()
