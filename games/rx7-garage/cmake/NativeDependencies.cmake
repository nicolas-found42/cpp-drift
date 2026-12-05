include(FetchContent)

if(METAL_CPP_ROOT)
    find_path(DRIFT_METAL_CPP_INCLUDE_DIR Metal/Metal.hpp
        PATHS "${METAL_CPP_ROOT}" "${METAL_CPP_ROOT}/metal-cpp"
        NO_DEFAULT_PATH REQUIRED)
else()
    find_path(DRIFT_METAL_CPP_INCLUDE_DIR Metal/Metal.hpp
        HINTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/metal-cpp")
    if(NOT DRIFT_METAL_CPP_INCLUDE_DIR)
        if(NOT DRIFT_FETCH_DEPENDENCIES)
            message(FATAL_ERROR "Set METAL_CPP_ROOT or enable DRIFT_FETCH_DEPENDENCIES.")
        endif()
        # Official Apple archive. These are C++ headers only, not runtime assets.
        FetchContent_Declare(drift_metal_headers
            URL "https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip"
            URL_HASH SHA256=4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4
            DOWNLOAD_EXTRACT_TIMESTAMP FALSE
            SYSTEM)
        FetchContent_MakeAvailable(drift_metal_headers)
        find_path(DRIFT_METAL_CPP_INCLUDE_DIR Metal/Metal.hpp
            PATHS "${drift_metal_headers_SOURCE_DIR}" "${drift_metal_headers_SOURCE_DIR}/metal-cpp"
            NO_DEFAULT_PATH REQUIRED)
    endif()
endif()
add_library(drift_metal_cpp INTERFACE)
target_include_directories(drift_metal_cpp SYSTEM INTERFACE "${DRIFT_METAL_CPP_INCLUDE_DIR}")

if(DRIFT_USE_SYSTEM_SDL2)
    # SDL_ResetKeyboard (focus-loss input clearing) arrived in 2.24.0.
    find_package(SDL2 2.24.0 CONFIG REQUIRED)
    if(NOT TARGET SDL2::SDL2-static)
        message(FATAL_ERROR
            "A static SDL2::SDL2-static target is required for a self-contained game. "
            "Use -DDRIFT_USE_SYSTEM_SDL2=OFF to build pinned SDL2 from source.")
    endif()
else()
    if(NOT DRIFT_FETCH_DEPENDENCIES AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_DRIFT_SDL2_SOURCE)
        message(FATAL_ERROR
            "Provide FETCHCONTENT_SOURCE_DIR_DRIFT_SDL2_SOURCE for offline SDL2 source, "
            "or set DRIFT_USE_SYSTEM_SDL2=ON / DRIFT_FETCH_DEPENDENCIES=ON.")
    endif()
    # Only the dependency uses C/Objective-C. Every game translation unit is
    # C++26 .cpp, and neither this project nor SDL2 enables Objective-C++.
    enable_language(C)
    set(SDL_SHARED OFF CACHE BOOL "" FORCE)
    set(SDL_STATIC ON CACHE BOOL "" FORCE)
    set(SDL_TEST OFF CACHE BOOL "" FORCE)
    set(SDL_TESTS OFF CACHE BOOL "" FORCE)
    set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
    set(SDL_WERROR OFF CACHE BOOL "" FORCE)
    set(SDL_METAL ON CACHE BOOL "" FORCE)
    set(SDL_RENDER_METAL OFF CACHE BOOL "" FORCE)
    set(SDL_OPENGL OFF CACHE BOOL "" FORCE)
    set(SDL_OPENGLES OFF CACHE BOOL "" FORCE)
    set(SDL_VULKAN OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(drift_sdl2_source
        URL "https://github.com/libsdl-org/SDL/releases/download/release-2.32.10/SDL2-2.32.10.tar.gz"
        URL_HASH SHA256=5f5993c530f084535c65a6879e9b26ad441169b3e25d789d83287040a9ca5165
        DOWNLOAD_EXTRACT_TIMESTAMP FALSE
        SYSTEM)
    FetchContent_MakeAvailable(drift_sdl2_source)
endif()

add_library(drift_sdl2 INTERFACE)
target_link_libraries(drift_sdl2 INTERFACE SDL2::SDL2-static)
# Mark the headers explicitly even when a user's installed SDL2 config omits
# SYSTEM. The upstream dependency itself does not receive our warning policy.
target_include_directories(drift_sdl2 SYSTEM INTERFACE
    "$<TARGET_PROPERTY:SDL2::SDL2-static,INTERFACE_INCLUDE_DIRECTORIES>")
