cmake_minimum_required(VERSION 3.25)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin")
    set(CMAKE_OSX_ARCHITECTURES arm64 CACHE STRING "macOS target architectures")
    set(CMAKE_OSX_DEPLOYMENT_TARGET 13.0 CACHE STRING "Minimum macOS version")
endif()

project(RX7GarageDrift
    VERSION 1.0.0
    DESCRIPTION "Procedural Mazda RX-7 drifting in a Tokyo parking garage (SDL2 + metal-cpp)"
    LANGUAGES CXX)

include(cmake/RequireCxx26.cmake)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(DRIFT_BUILD_GAME "Build the SDL2 game executable" ON)
if(APPLE)
    set(_drift_default_renderer Metal)
else()
    set(_drift_default_renderer OpenGL)
endif()
set(DRIFT_RENDERER "${_drift_default_renderer}" CACHE STRING "Game renderer: Metal or OpenGL")
set_property(CACHE DRIFT_RENDERER PROPERTY STRINGS Metal OpenGL)
option(DRIFT_BUILD_TESTS "Build the headless CTest suite" ON)
option(DRIFT_FETCH_DEPENDENCIES "Allow downloads of pinned dependencies" ON)
option(DRIFT_FETCH_SDL2 "Allow downloading SDL2 when a local static copy is unavailable" ON)
option(DRIFT_USE_SYSTEM_SDL2 "Prefer an installed static SDL2" OFF)
set(DRIFT_APPLE_CPU apple-m1 CACHE STRING "Apple Silicon release optimization CPU")
set(METAL_CPP_DIR "" CACHE PATH "Directory containing metal-cpp (with Metal/Metal.hpp inside)")

# ---------------------------------------------------------------------------------------------
# Strict warnings for first-party code only. Third-party headers come in as SYSTEM includes.
# ---------------------------------------------------------------------------------------------
set(DRIFT_WARNINGS
    -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror)

function(drift_strict target)
    target_compile_options(${target} PRIVATE ${DRIFT_WARNINGS} -ffp-contract=off)
    if(APPLE AND CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
        target_compile_options(${target} PRIVATE "$<$<CONFIG:Release>:-mcpu=${DRIFT_APPLE_CPU}>")
    endif()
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
    physics/src/garage_courses.cpp
    physics/src/simulation.cpp
    physics/src/timestep.cpp
    physics/src/drift_ai.cpp
    physics/src/descent.cpp
    physics/src/drift_ai_weights.cpp)
target_include_directories(drift_physics PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/physics/include)
drift_strict(drift_physics)

# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------
if(DRIFT_BUILD_TESTS)
    find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
    enable_testing()
    set(DRIFT_CASE_SOURCES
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
        tests/test_training.cpp
        tests/test_drift_ai.cpp)
    add_executable(drift_tests
        tests/test_main.cpp
        ${DRIFT_CASE_SOURCES}
        game/meshgen.cpp
        game/car_mesh.cpp
        game/hud.cpp
        game/hud_atlas.cpp
        game/synth.cpp
        game/cli.cpp)
    target_include_directories(drift_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
        ${CMAKE_CURRENT_SOURCE_DIR}/tools
        ${CMAKE_CURRENT_SOURCE_DIR}/game)
    target_link_libraries(drift_tests PRIVATE drift_physics)
    drift_strict(drift_tests)

    # Tuning bench (not a test): prints handling figures for every engine map and diff preset.
    add_executable(drift_bench tools/drift_bench.cpp)
    target_include_directories(drift_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(drift_bench PRIVATE drift_physics)
    drift_strict(drift_bench)

    add_executable(handling_bench tools/handling_bench.cpp)
    target_include_directories(handling_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(handling_bench PRIVATE drift_physics)
    drift_strict(handling_bench)
    add_test(NAME handling.feedback_gate COMMAND Python3::Interpreter
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_handling_feedback.py $<TARGET_FILE:handling_bench>)
    set_tests_properties(handling.feedback_gate PROPERTIES LABELS handling TIMEOUT 120)

    # Car exporter (not a test): the procedural RX-7 as a GLB, for tools/glb_scan.py --compare.
    add_executable(car_glb tools/car_glb.cpp game/meshgen.cpp game/car_mesh.cpp)
    target_include_directories(car_glb PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/game)
    target_link_libraries(car_glb PRIVATE drift_physics)
    drift_strict(car_glb)

    # Headless AI trainer and evaluator (zero SDL/audio dependencies).
    set(DRIFT_AI_TRAIN_SOURCES tools/drift_ai_train.cpp)
    if(APPLE AND NOT EMSCRIPTEN AND DRIFT_RENDERER STREQUAL "Metal")
        enable_language(OBJCXX)
        list(APPEND DRIFT_AI_TRAIN_SOURCES tools/drift_ai_metal.mm)
        set_source_files_properties(tools/drift_ai_metal.mm PROPERTIES
            COMPILE_OPTIONS "-fobjc-arc;-O3")
    endif()
    add_executable(drift_ai_train ${DRIFT_AI_TRAIN_SOURCES})
    target_link_libraries(drift_ai_train PRIVATE drift_physics)
    add_test(NAME ai.trainer_self_test COMMAND drift_ai_train --self-test)
    set_tests_properties(ai.trainer_self_test PROPERTIES LABELS ai TIMEOUT 120)
    add_test(NAME ai.trainer_no_eval COMMAND Python3::Interpreter
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ai_train_no_eval.py
        $<TARGET_FILE:drift_ai_train> $<TARGET_FILE:drift_ai_bench>)
    set_tests_properties(ai.trainer_no_eval PROPERTIES LABELS ai TIMEOUT 120)
    if(APPLE)
        target_link_libraries(drift_ai_train PRIVATE "-framework Accelerate")
        target_compile_definitions(drift_ai_train PRIVATE DRIFT_HAS_ACCELERATE=1 ACCELERATE_NEW_LAPACK=1)
        if(NOT EMSCRIPTEN AND DRIFT_RENDERER STREQUAL "Metal")
            target_link_libraries(drift_ai_train PRIVATE "-framework Metal" "-framework Foundation" "-framework CoreML")
            # The weight-free program travels with the trainer. No Python at runtime.
            add_custom_command(TARGET drift_ai_train POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_directory
                    "${CMAKE_CURRENT_SOURCE_DIR}/tools/rollout.mlpackage"
                    "$<TARGET_FILE_DIR:drift_ai_train>/rollout.mlpackage"
                VERBATIM)
            set_property(TARGET drift_ai_train APPEND PROPERTY LINK_DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/rollout.mlpackage/Manifest.json"
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/rollout.mlpackage/Data/com.apple.CoreML/model.mlmodel")
            target_compile_definitions(drift_ai_train PRIVATE DRIFT_HAS_METAL_TRAIN=1)
        endif()
    endif()
    drift_strict(drift_ai_train)

    add_executable(drift_ai_bench tools/drift_ai_bench.cpp)
    target_link_libraries(drift_ai_bench PRIVATE drift_physics)
    drift_strict(drift_ai_bench)

    add_executable(drift_ai_recover tools/drift_ai_recover.cpp)
    target_link_libraries(drift_ai_recover PRIVATE drift_physics)
    drift_strict(drift_ai_recover)
    add_test(NAME ai.recovery_self_test COMMAND drift_ai_recover --self-test)
    set_tests_properties(ai.recovery_self_test PROPERTIES LABELS ai TIMEOUT 120)

    add_executable(drift_ai_imitate tools/drift_ai_imitate.cpp)
    target_link_libraries(drift_ai_imitate PRIVATE drift_physics)
    if(APPLE)
        target_link_libraries(drift_ai_imitate PRIVATE "-framework Accelerate")
        target_compile_definitions(drift_ai_imitate PRIVATE DRIFT_HAS_ACCELERATE=1 ACCELERATE_NEW_LAPACK=1)
    endif()
    drift_strict(drift_ai_imitate)
    add_test(NAME ai.imitate_self_test COMMAND drift_ai_imitate --self-test)
    set_tests_properties(ai.imitate_self_test PROPERTIES LABELS ai TIMEOUT 120)

    # Register the same case IDs the test binary accepts. Track edits to existing
    # source files so adding or renaming a case updates CTest on the next build.
    foreach(source IN LISTS DRIFT_CASE_SOURCES)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
        file(STRINGS "${source}" cases REGEX "^TEST_CASE[(]")
        foreach(case IN LISTS cases)
            if(NOT case MATCHES "^TEST_CASE[(]([a-zA-Z0-9_]+), *([a-zA-Z0-9_]+)[)]")
                message(FATAL_ERROR "Cannot register test declaration in ${source}: ${case}")
            endif()
            set(suite "${CMAKE_MATCH_1}")
            set(id "${suite}.${CMAKE_MATCH_2}")
            add_test(NAME "${id}" COMMAND drift_tests "${id}")
            set_tests_properties("${id}" PROPERTIES LABELS "${suite}" TIMEOUT 120
                ENVIRONMENT "ASAN_OPTIONS=abort_on_error=1:halt_on_error=1:detect_stack_use_after_return=1;UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
        endforeach()
    endforeach()

    # The exporter's GLB must open in the scanner and measure what the exporter claims about
    # it: one test writes it, the next reads it back.
    add_test(NAME car_glb COMMAND car_glb ${CMAKE_BINARY_DIR}/rx7drift_car.glb)
    add_test(NAME glb_scan COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tools/glb_scan.py
        ${CMAKE_BINARY_DIR}/rx7drift_car.glb --brief --check)
    set_tests_properties(car_glb PROPERTIES LABELS asset FIXTURES_SETUP exported_car TIMEOUT 120)
    set_tests_properties(glb_scan PROPERTIES LABELS asset FIXTURES_REQUIRED exported_car TIMEOUT 300)
endif()

# ---------------------------------------------------------------------------------------------
# Game (SDL2 and the selected renderer)
# ---------------------------------------------------------------------------------------------
if(DRIFT_BUILD_GAME)
    if(DRIFT_RENDERER STREQUAL "Metal")
        if(NOT APPLE OR NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64" OR
           CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS 13.0)
            message(FATAL_ERROR "The Metal renderer requires arm64 macOS 13.0 or newer.")
        endif()
        set(render_sources game/renderer.cpp game/metal_impl.cpp)
    elseif(DRIFT_RENDERER STREQUAL "OpenGL")
        set(render_sources game/opengl_renderer.cpp)
    else()
        message(FATAL_ERROR "DRIFT_RENDERER must be Metal or OpenGL.")
    endif()
    if(NOT EMSCRIPTEN)
        include(cmake/NativeDependencies.cmake)
    endif()
    add_executable(rx7drift
        game/main.cpp
        ${render_sources}
        game/meshgen.cpp
        game/car_mesh.cpp
        game/hud.cpp
        game/hud_atlas.cpp
        game/synth.cpp
        game/audio.cpp
        game/cli.cpp)
    target_include_directories(rx7drift PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/game")
    target_link_libraries(rx7drift PRIVATE drift_physics)
    if(EMSCRIPTEN)
        # Mirror the packaged start screen when opening the raw browser build.
        foreach(asset hub/hub.css hub/rotor.svg hub/wordmark.svg hub/start.webp
                      game/assets/fonts/noto-sans-condensed-NotoSans-CondensedSemiBold.ttf
                      game/assets/fonts/noto-sans-condensed-OFL.txt)
            configure_file("${asset}" "${CMAKE_CURRENT_BINARY_DIR}/bin/${asset}" COPYONLY)
        endforeach()
        target_compile_options(rx7drift PRIVATE -sUSE_SDL=2 -fexceptions)
        target_link_options(rx7drift PRIVATE -sUSE_SDL=2 -fexceptions
            -sMIN_WEBGL_VERSION=2 -sMAX_WEBGL_VERSION=2 -sASYNCIFY=1
            -sALLOW_MEMORY_GROWTH=1 -sSINGLE_FILE=1 -sSINGLE_FILE_BINARY_ENCODE=0
            "-sEXPORTED_RUNTIME_METHODS=['callMain']"
            --shell-file "${CMAKE_CURRENT_SOURCE_DIR}/hub/play-shell.html")
        set_target_properties(rx7drift PROPERTIES OUTPUT_NAME play SUFFIX .html
            LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/hub/play-shell.html")
    else()
        target_include_directories(rx7drift SYSTEM PRIVATE
            "$<TARGET_PROPERTY:${DRIFT_SDL_TARGET},INTERFACE_INCLUDE_DIRECTORIES>")
        target_link_libraries(rx7drift PRIVATE ${DRIFT_SDL_TARGET})
    endif()
    if(DRIFT_RENDERER STREQUAL "Metal")
        find_library(METAL_FRAMEWORK Metal REQUIRED)
        find_library(QUARTZCORE_FRAMEWORK QuartzCore REQUIRED)
        find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
        target_include_directories(rx7drift SYSTEM PRIVATE "${METAL_CPP_INCLUDE_DIR}")
        target_link_libraries(rx7drift PRIVATE
            ${METAL_FRAMEWORK} ${QUARTZCORE_FRAMEWORK} ${FOUNDATION_FRAMEWORK})

        if(APPLE AND NOT EMSCRIPTEN)
            # Offscreen Metal 4x MSAA top-down drone renderer for tools/drift_ai_tui.py (zero SDL).
            add_executable(drift_drone_render
                tools/drift_drone_render.cpp
                game/meshgen.cpp
                game/car_mesh.cpp
                game/metal_impl.cpp)
            target_include_directories(drift_drone_render PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/game")
            target_include_directories(drift_drone_render SYSTEM PRIVATE "${METAL_CPP_INCLUDE_DIR}")
            target_link_libraries(drift_drone_render PRIVATE
                drift_physics ${METAL_FRAMEWORK} ${QUARTZCORE_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
            drift_strict(drift_drone_render)
        endif()
    else()
        target_compile_definitions(rx7drift PRIVATE DRIFT_RENDER_OPENGL)
    endif()
    drift_strict(rx7drift)
    if(MINGW)
        # Keep the release launchable outside a MinGW or MSYS2 shell.
        target_link_options(rx7drift PRIVATE "$<$<CONFIG:Release>:-static>")
    endif()
    set_target_properties(rx7drift PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    if(APPLE)
        set_target_properties(rx7drift PROPERTIES
            MACOSX_BUNDLE ON
            MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Info.plist.in"
            MACOSX_BUNDLE_BUNDLE_NAME "RX-7 Drift"
            MACOSX_BUNDLE_GUI_IDENTIFIER io.github.nicolas-found42.rx7drift
            MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}"
            MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}")
        add_custom_command(TARGET rx7drift POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E create_symlink
                "rx7drift.app/Contents/MacOS/rx7drift" "$<TARGET_FILE_DIR:rx7drift>/../../../rx7drift"
            VERBATIM)
    endif()
    if(DRIFT_BUILD_TESTS AND NOT EMSCRIPTEN)
        add_executable(drift_controller_check tests/test_controller.cpp)
        target_include_directories(drift_controller_check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/game")
        target_include_directories(drift_controller_check SYSTEM PRIVATE
            "$<TARGET_PROPERTY:${DRIFT_SDL_TARGET},INTERFACE_INCLUDE_DIRECTORIES>")
        target_link_libraries(drift_controller_check PRIVATE ${DRIFT_SDL_TARGET})
        drift_strict(drift_controller_check)
        add_test(NAME input.virtual_controller_fallback COMMAND drift_controller_check)
        set_tests_properties(input.virtual_controller_fallback PROPERTIES LABELS input TIMEOUT 30)
    endif()
    install(TARGETS rx7drift BUNDLE DESTINATION . RUNTIME DESTINATION bin)
endif()
