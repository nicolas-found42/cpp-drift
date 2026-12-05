# Test the compiler, not just CMake's compiler-version table. Older CMake versions
# know the value 26 but may not know a newer Apple Clang's accepted spelling.
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$")
    message(FATAL_ERROR "Use a Clang, Apple Clang, or GCC compiler with C++26 mode.")
endif()

include(CheckCXXSourceCompiles)
set(_drift_saved_required_flags "${CMAKE_REQUIRED_FLAGS}")
set(_drift_saved_standard "${CMAKE_CXX_STANDARD}")
set(_drift_saved_extensions "${CMAKE_CXX_EXTENSIONS}")
set(CMAKE_CXX_STANDARD "")
# Do not let CMake append -std=c++17 for its default dialect after our probe
# flag. The explicit -std=c++26/-std=c++2c below still disables GNU extensions.
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_REQUIRED_FLAGS "${_drift_saved_required_flags} -std=c++26")
check_cxx_source_compiles("
    #if __cplusplus <= 202302L
    #error The requested compiler mode is not C++26.
    #endif
    int main() { return 0; }
" DRIFT_HAS_CXX26)

if(DRIFT_HAS_CXX26)
    set(DRIFT_CXX26_FLAG -std=c++26)
else()
    set(CMAKE_REQUIRED_FLAGS "${_drift_saved_required_flags} -std=c++2c")
    check_cxx_source_compiles("
        #if __cplusplus <= 202302L
        #error The requested compiler mode is not C++26.
        #endif
        int main() { return 0; }
    " DRIFT_HAS_CXX2C)
    if(NOT DRIFT_HAS_CXX2C)
        message(FATAL_ERROR
            "C++26 is required. This compiler accepts neither a genuine -std=c++26 "
            "nor -std=c++2c mode. Select a recent Clang using CXX before configuring. "
            "The project will not silently downgrade to C++23.")
    endif()
    set(DRIFT_CXX26_FLAG -std=c++2c)
endif()

set(CMAKE_REQUIRED_FLAGS "${_drift_saved_required_flags}")
set(CMAKE_CXX_EXTENSIONS "${_drift_saved_extensions}")
if(NOT _drift_saved_standard STREQUAL "")
    set(CMAKE_CXX_STANDARD "${_drift_saved_standard}")
endif()
set(CMAKE_CXX26_STANDARD_COMPILE_OPTION "${DRIFT_CXX26_FLAG}")
set(CMAKE_CXX26_EXTENSION_COMPILE_OPTION "${DRIFT_CXX26_FLAG}")
unset(_drift_saved_standard)
unset(_drift_saved_required_flags)
unset(_drift_saved_extensions)
