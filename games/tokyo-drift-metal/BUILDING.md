# Building Tokyo Rotary

The game targets native **arm64 Apple Silicon macOS 13 or newer**, using SDL2 for
the window, events and audio device, and Apple's metal-cpp interface for Metal.
Every project translation unit is `.cpp` compiled in required C++26 mode. There
are no `.mm` files, models, images, font files, audio recordings or precompiled
shader libraries. The SDL2 dependency internally uses Apple's C/Objective-C
platform implementation; the game does not use Objective-C or Objective-C++.

## Prerequisites

- An Apple Silicon Mac with a current macOS SDK/Xcode Command Line Tools.
- CMake 3.28 or newer and Ninja.
- A Clang/AppleClang compiler that accepts `-std=c++26` or `-std=c++2c` and reports
  `__cplusplus > 202302L`. The configure step compiles an actual probe and stops
  with a clear error if the compiler is too old. It does not substitute C++23.
- Internet access for the first build, or local copies of the two source dependencies.

If you use Homebrew, `brew install cmake ninja` supplies the build tools. If your
AppleClang is too old, `brew install llvm` supplies an alternative compiler. Select
it explicitly when configuring a fresh build directory:

```sh
cmake --preset debug \
  -DCMAKE_CXX_COMPILER="$(brew --prefix llvm)/bin/clang++" \
  -DCMAKE_C_COMPILER="$(brew --prefix llvm)/bin/clang"
```

C++26 compiler mode does not mean a toolchain implements every future C++26 library
feature. This project deliberately uses available standard-library facilities,
while enforcing the requested language mode on every game and test source.

## Debug build, tests, and play

From the project directory:

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug --output-on-failure
./build/debug/tokyo_drift.app/Contents/MacOS/tokyo_drift
```

The debug preset compiles and links all project code with:

```text
-O1 -g -fno-omit-frame-pointer
-fsanitize=address,undefined -fno-sanitize-recover=all
```

Tests run without a display server, SDL2 or Metal. The game requires a logged-in
macOS GUI session. To build, test and run the automated graphical smoke sequence:

```sh
bash scripts/validate-macos.sh
```

The smoke sequence is not a substitute for human verification of steering feel,
image quality, flicker, sound or moving between Retina and non-Retina displays.
Record those results using the supplied validation checklist.

## Optimized release

```sh
cmake --preset release
cmake --build --preset release
open build/release/tokyo_drift.app
```

The release build targets arm64 with `-O3 -mcpu=apple-m1 -flto=thin` on project
compile and link commands. `apple-m1` gives a baseline for Apple Silicon; override
with `-DDRIFT_APPLE_CPU=native` to optimize specifically for the build machine.
There is no `-ffast-math`; non-finite defenses and reproducible step ordering are
kept. `-ffp-contract=off` prevents compiler-dependent multiply/add contraction.

The executable is at
`build/release/tokyo_drift.app/Contents/MacOS/tokyo_drift`. It is also directly
launchable in Terminal. Keeping the `.app` bundle preserves its explicit
`NSHighResolutionCapable` metadata for Retina. The entire `.app` can be copied to
another compatible Mac without installing SDL2. The release executable links
SDL2 statically and uses Apple's system frameworks and standard runtime. Normal
macOS signing/notarization for public distribution is a separate release step.

To verify the architecture and linked libraries on a Mac:

```sh
lipo -archs build/release/tokyo_drift.app/Contents/MacOS/tokyo_drift
otool -L build/release/tokyo_drift.app/Contents/MacOS/tokyo_drift
```

Expected architecture: `arm64`. No `libSDL2.dylib` should appear. A sanitized
debug executable may additionally depend on the compiler's sanitizer runtimes;
the release build is the distributable standalone build.

## Headless C++26 build on other hosts

The physics static library and test runners have no Apple, SDL2, audio-device,
graphics or window-server dependencies. A compiler supporting C++26 mode is the
only language requirement. On Linux with GCC 14 or an appropriate Clang:

```sh
cmake --preset debug -DDRIFT_BUILD_GAME=OFF -DCMAKE_CXX_COMPILER=g++
cmake --build --preset debug
ctest --preset debug --output-on-failure
```

This is an explicit physics/DSP/layout test build, not a Linux version of the
Metal game. No dependency download or framework detection occurs in this path.
The macOS architecture cache variable is harmless and unused on a Linux host;
CPU-specific Apple flags are guarded by `APPLE` in CMake.

Some Linux containers run all programs under a tracing supervisor. LeakSanitizer
cannot operate under `ptrace` and reports that platform limitation before it can
report leaks. Only when that specific diagnostic occurs, a host-only workaround
is available:

```sh
ASAN_OPTIONS=detect_leaks=0 ctest --preset debug --output-on-failure
```

This disables LeakSanitizer for that invocation, not AddressSanitizer's memory
access checks or UndefinedBehaviorSanitizer. The preset inherits explicit host
options and still enforces immediate failure on ASan/UBSan errors. The normal
macOS command above keeps the sanitizer defaults; no leak check is globally
disabled by the project.

## Dependency discovery and offline builds

The default build fetches and statically builds SDL2 **2.32.10**, then downloads
Apple's **metal-cpp_26** headers. Both archives have verified SHA256 pins in
`cmake/Dependencies.cmake`; there are no floating Git branches. Downloaded
dependencies live in the build directory, not runtime asset folders.

To provide local sources and avoid downloads:

```sh
cmake --preset debug \
  -DDRIFT_FETCH_DEPENDENCIES=OFF \
  -DMETAL_CPP_ROOT=/absolute/path/to/metal-cpp \
  -DFETCHCONTENT_SOURCE_DIR_DRIFT_SDL2_SOURCE=/absolute/path/to/SDL2-2.32.10
```

Alternatively, a static SDL2 CMake package can be selected with
`-DDRIFT_USE_SYSTEM_SDL2=ON`. It must export `SDL2::SDL2-static`; a dynamic-only
installation is rejected so the executable cannot silently acquire an external
SDL2 runtime dependency. Set `SDL2_DIR` if that package is outside CMake's normal
search paths.

SDL2 and metal-cpp include paths are `SYSTEM`. Our warnings remain errors:

```text
-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror
```

The Metal target also enables `-fblocks` for block ABI declarations in Apple's
C++ headers. That flag does not switch the source language to Objective-C++.
`NS_PRIVATE_IMPLEMENTATION`, `CA_PRIVATE_IMPLEMENTATION`, and
`MTL_PRIVATE_IMPLEMENTATION` are defined in just `src/metal_implementation.cpp`.

## Primary references

- [Apple: Get started with Metal-cpp](https://developer.apple.com/metal/cpp/)
- [SDL2: SDL_Metal_CreateView](https://wiki.libsdl.org/SDL2/SDL_Metal_CreateView)
- [SDL2: SDL_Metal_GetDrawableSize](https://wiki.libsdl.org/SDL2/SDL_Metal_GetDrawableSize)
- [CMake: CXX_STANDARD and required standard behavior](https://cmake.org/cmake/help/latest/prop_tgt/CXX_STANDARD.html)
- [SDL2 2.32.10 source release](https://github.com/libsdl-org/SDL/releases/tag/release-2.32.10)

The included GitHub Actions workflow builds arm64 debug/release binaries and
runs headless sanitized tests. Its presence is not evidence that a macOS CI run
has occurred; the supplied validation report distinguishes completed checks.
