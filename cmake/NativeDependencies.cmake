include(FetchContent)

if(DRIFT_RENDERER STREQUAL "Metal")
    if(METAL_CPP_DIR)
        find_path(METAL_CPP_INCLUDE_DIR Metal/Metal.hpp
            PATHS "${METAL_CPP_DIR}" "${METAL_CPP_DIR}/metal-cpp" NO_DEFAULT_PATH REQUIRED)
    else()
        find_path(METAL_CPP_INCLUDE_DIR Metal/Metal.hpp
            HINTS "$ENV{METAL_CPP_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/third_party/metal-cpp"
            PATHS /opt/homebrew/include/metal-cpp /usr/local/include/metal-cpp
            NO_CMAKE_SYSTEM_PATH)
    endif()
    if(NOT METAL_CPP_INCLUDE_DIR)
        if(NOT DRIFT_FETCH_DEPENDENCIES AND NOT FETCHCONTENT_SOURCE_DIR_METAL_CPP)
            message(FATAL_ERROR "Provide METAL_CPP_DIR for offline builds or enable DRIFT_FETCH_DEPENDENCIES.")
        endif()
        FetchContent_Declare(metal_cpp
            URL https://developer.apple.com/metal/cpp/files/metal-cpp_macOS15.2_iOS18.2.zip
            URL_HASH SHA256=3437e4abfbd3d45217f34772ef3502f31ba3358e5fb6ac9d0ca952a047bcfe25
            DOWNLOAD_EXTRACT_TIMESTAMP FALSE SYSTEM)
        FetchContent_MakeAvailable(metal_cpp)
        find_path(METAL_CPP_INCLUDE_DIR Metal/Metal.hpp
            PATHS "${metal_cpp_SOURCE_DIR}" "${metal_cpp_SOURCE_DIR}/metal-cpp" NO_DEFAULT_PATH REQUIRED)
    endif()
endif()

if(DRIFT_USE_SYSTEM_SDL2 OR NOT DRIFT_FETCH_SDL2)
    find_package(SDL2 2.24.0 CONFIG REQUIRED)
    if(NOT TARGET SDL2::SDL2-static)
        message(FATAL_ERROR "The installed SDL2 must provide SDL2::SDL2-static.")
    endif()
else()
    if(NOT DRIFT_FETCH_DEPENDENCIES AND NOT FETCHCONTENT_SOURCE_DIR_SDL2)
        message(FATAL_ERROR "Provide FETCHCONTENT_SOURCE_DIR_SDL2 or a static system SDL2 for offline builds.")
    endif()
    enable_language(C)
    if(APPLE)
        enable_language(OBJC)
    endif()
    set(SDL_SHARED OFF CACHE BOOL "" FORCE)
    set(SDL_STATIC ON CACHE BOOL "" FORCE)
    set(SDL_TEST OFF CACHE BOOL "" FORCE)
    set(SDL_TESTS OFF CACHE BOOL "" FORCE)
    set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
    set(SDL2_DISABLE_SDL2MAIN ON CACHE BOOL "" FORCE)
    FetchContent_Declare(SDL2
        URL https://github.com/libsdl-org/SDL/releases/download/release-2.32.10/SDL2-2.32.10.tar.gz
        URL_HASH SHA256=5f5993c530f084535c65a6879e9b26ad441169b3e25d789d83287040a9ca5165
        DOWNLOAD_EXTRACT_TIMESTAMP FALSE SYSTEM)
    FetchContent_MakeAvailable(SDL2)
endif()
set(DRIFT_SDL_TARGET SDL2::SDL2-static)
