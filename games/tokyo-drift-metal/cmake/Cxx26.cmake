# Some CMake releases recognize CXX_STANDARD=26 before they know a particular
# AppleClang version's flag. Probe the real compiler, then teach CMake that exact
# flag. This is deliberately not a C++23 fallback.
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    message(FATAL_ERROR "Use a Clang/AppleClang or GCC compiler supporting C++26 mode.")
endif()

include(CheckCXXSourceCompiles)
set(_drift_saved_required_flags "${CMAKE_REQUIRED_FLAGS}")
# Avoid an unsupported CMake flag table preventing the probe itself. The probe
# always carries an explicit C++26 flag and rejects __cplusplus <= C++23.
unset(CMAKE_CXX_STANDARD)
set(_drift_probe [=[
    #if !defined(__cplusplus) || __cplusplus <= 202302L
    #error C++26 compiler mode is required
    #endif
    int main() { return 0; }
]=])
set(CMAKE_REQUIRED_FLAGS "${_drift_saved_required_flags} -std=c++26")
check_cxx_source_compiles("${_drift_probe}" DRIFT_HAS_STD_CXX26)
if(DRIFT_HAS_STD_CXX26)
    set(_drift_standard_flag "-std=c++26")
else()
    set(CMAKE_REQUIRED_FLAGS "${_drift_saved_required_flags} -std=c++2c")
    check_cxx_source_compiles("${_drift_probe}" DRIFT_HAS_STD_CXX2C)
    if(NOT DRIFT_HAS_STD_CXX2C)
        message(FATAL_ERROR
            "The selected compiler does not accept C++26 mode (-std=c++26 or -std=c++2c). "
            "Select a newer AppleClang/Clang with -DCMAKE_CXX_COMPILER=... . "
            "The project will not silently downgrade to C++23.")
    endif()
    set(_drift_standard_flag "-std=c++2c")
endif()
set(CMAKE_REQUIRED_FLAGS "${_drift_saved_required_flags}")
set(CMAKE_CXX26_STANDARD_COMPILE_OPTION "${_drift_standard_flag}")
set(CMAKE_CXX26_EXTENSION_COMPILE_OPTION "${_drift_standard_flag}")
message(STATUS "Required C++26 mode verified: ${_drift_standard_flag}")
unset(_drift_saved_required_flags)
unset(_drift_standard_flag)
unset(_drift_probe)
