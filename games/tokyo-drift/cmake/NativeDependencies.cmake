include(FetchContent)

# These are build dependencies, not game assets. SDL is statically linked by
# default, so the release executable needs no separately installed SDL dylib.
if(DRIFT_USE_SYSTEM_SDL2)
    find_package(SDL2 2.0.14 CONFIG REQUIRED)
    if(NOT TARGET SDL2::SDL2-static)
        message(FATAL_ERROR "A static SDL2 package is required for a standalone executable. Disable DRIFT_USE_SYSTEM_SDL2 to fetch it.")
    endif()
else()
    # Only SDL's upstream platform implementation uses C/Objective-C. Enabling
    # these in the parent also avoids SDL's documented subproject .m issue;
    # every source in our game and tests remains a .cpp compiled as C++26.
    enable_language(C OBJC)
    set(SDL_SHARED OFF CACHE BOOL "" FORCE)
    set(SDL_STATIC ON CACHE BOOL "" FORCE)
    set(SDL_TEST OFF CACHE BOOL "" FORCE)
    set(SDL_TESTS OFF CACHE BOOL "" FORCE)
    set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
    set(SDL_METAL ON CACHE BOOL "" FORCE)
    set(SDL_RENDER_METAL OFF CACHE BOOL "" FORCE)
    set(SDL_OPENGL OFF CACHE BOOL "" FORCE)
    set(SDL_OPENGLES OFF CACHE BOOL "" FORCE)
    set(SDL_VULKAN OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(SDL2
        URL https://www.libsdl.org/release/SDL2-2.32.10.tar.gz
        URL_HASH SHA256=5f5993c530f084535c65a6879e9b26ad441169b3e25d789d83287040a9ca5165
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SYSTEM)
    FetchContent_MakeAvailable(SDL2)
endif()

add_library(drift_sdl2 INTERFACE)
target_link_libraries(drift_sdl2 INTERFACE SDL2::SDL2-static)
target_include_directories(drift_sdl2 SYSTEM INTERFACE
    "$<TARGET_PROPERTY:SDL2::SDL2-static,INTERFACE_INCLUDE_DIRECTORIES>")

find_path(DRIFT_METAL_CPP_INCLUDE_DIR Metal/Metal.hpp
    HINTS "${METAL_CPP_ROOT}" ENV METAL_CPP_ROOT
    PATH_SUFFIXES metal-cpp)
if(NOT DRIFT_METAL_CPP_INCLUDE_DIR)
    FetchContent_Declare(metal_cpp
        URL https://developer.apple.com/metal/cpp/files/metal-cpp_macOS15.2_iOS18.2.zip
        URL_HASH SHA256=3437e4abfbd3d45217f34772ef3502f31ba3358e5fb6ac9d0ca952a047bcfe25
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(metal_cpp)
    set(DRIFT_METAL_CPP_INCLUDE_DIR "${metal_cpp_SOURCE_DIR}")
endif()
if(NOT EXISTS "${DRIFT_METAL_CPP_INCLUDE_DIR}/Metal/Metal.hpp")
    message(FATAL_ERROR "metal-cpp headers are missing. Set METAL_CPP_ROOT to the folder containing Metal/Metal.hpp.")
endif()
add_library(drift_metal_cpp INTERFACE)
target_include_directories(drift_metal_cpp SYSTEM INTERFACE "${DRIFT_METAL_CPP_INCLUDE_DIR}")
