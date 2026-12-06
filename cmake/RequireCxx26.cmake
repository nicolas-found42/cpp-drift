include(CheckCXXSourceCompiles)

# Probe the actual language mode even if CMake knows a flag for this compiler.
# A compile-only probe also works when the debug preset supplies sanitizer flags.
function(drift_probe_cxx26)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    set(probe [=[
        static_assert(__cplusplus > 202302L, "C++26 mode required");
        int main() { return 0; }
    ]=])
    # The standard flag must come after any flags set by CMake for a target.
    set(CMAKE_CXX_STANDARD "")
    set(required_flags "${CMAKE_REQUIRED_FLAGS}")
    foreach(spelling IN ITEMS c++26 c++2c)
        string(MAKE_C_IDENTIFIER "${spelling}" flag_id)
        set(CMAKE_REQUIRED_FLAGS "${required_flags} -std=${spelling}")
        check_cxx_source_compiles("${probe}" "DRIFT_CXX26_${flag_id}")
        if(DRIFT_CXX26_${flag_id})
            set(CMAKE_CXX26_STANDARD_COMPILE_OPTION "-std=${spelling}" PARENT_SCOPE)
            message(STATUS "Verified C++26 compiler mode: -std=${spelling}")
            return()
        endif()
    endforeach()
    message(FATAL_ERROR "A C++26 compiler accepting -std=c++26 or -std=c++2c is required.")
endfunction()

drift_probe_cxx26()
