# TOKYO / NIGHT SHIFT

A procedural Mazda RX-7 FD drifting game for **arm64 Apple Silicon macOS**, written in **pure C++26**. SDL2 handles the window, input, controller, and PCM audio; Apple's **metal-cpp** provides the Metal renderer. The game loads no models, images, fonts, shader binaries, or sound files.

The Apple Silicon release build, all 24 CTest cases, and the native Metal smoke run passed. The smoke run exercised collisions, resize, mute, camera changes, and reset, and produced five frame captures. [Validation record](VALIDATION.md)

## Build and play on your Mac

Requirements:

- An Apple Silicon Mac running macOS 13 or later, outside Rosetta.
- Xcode or its command-line tools and a Clang compiler that accepts actual C++26 mode (`-std=c++26` or `-std=c++2c`). Configuration fails if neither mode is supported.
- CMake 3.25 or newer and Ninja.
- Internet access on the first native configure, unless SDL2 and metal-cpp are already supplied locally.

From this directory:

```sh
cmake --preset release
cmake --build --preset release
./build/release/tokyo-drift
```

The release preset targets `arm64` and applies `-O3`, `-mcpu=apple-m1`, and `-flto=thin`. Targeting M1 keeps the executable suitable for later Apple Silicon generations. To optimize only for the build machine, configure with `-DDRIFT_APPLE_CPU=native`.

If the selected Apple Clang cannot enter C++26 mode, choose a newer Clang explicitly when creating a fresh build directory. For example, with Homebrew LLVM installed:

```sh
CXX="$(brew --prefix llvm)/bin/clang++" cmake --preset debug
cmake --build --preset debug
ctest --preset debug --output-on-failure
./build/debug/tokyo-drift
```

Choose the compiler before the first configure for a build directory. If you already configured with another compiler, use a fresh directory or remove that preset's generated build directory before changing it. The project does not downgrade the requested language mode to C++23.

## Controls

| Action | Keyboard | Controller |
| --- | --- | --- |
| Accelerate | W / Up | Right trigger |
| Brake | S / Down | Left trigger |
| Steer | A/D or Left/Right | Left stick |
| Handbrake | Space | A |
| Reverse | Hold Shift while accelerating | Hold left bumper while accelerating |
| Reset car and current run | R | X |
| Toggle sound | M | Back |
| Cycle camera | C | Y |
| Toggle control help | H | — |
| Pause / resume | P | Start |
| Quit | Escape | — |

Start in the clear center aisle. Build speed, turn, and briefly tap the handbrake to rotate the rear. Release the handbrake, counter-steer toward the direction of travel, and use partial throttle on a controller or short throttle inputs on the keyboard to sustain the slide. The five-speed automatic gearbox lets you concentrate on placement and throttle. Forward/reverse changes brake the car first if it is still moving the opposite way.

Earn points while moving forward above 5 m/s with a drift angle between 10 and 70 degrees. Longer chains increase the multiplier. Straightening banks the chain after a short grace period; hitting a pillar or wall cancels the current chain. R starts a fresh run and retains the session's best chain. Losing keyboard focus pauses the game; press P after returning.

## Debug, sanitizers, and native verification

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug --output-on-failure
./build/debug/tokyo-drift
```

All first-party game, simulation, and test sources use:

```text
-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror
```

The debug build adds these to compilation and executable linking:

```text
-O1 -g -fno-omit-frame-pointer
-fsanitize=address,undefined -fno-sanitize-recover=all
```

The headless tests have no SDL2, Metal, Apple framework, or window-server dependency. They use a small built-in C++ test runner and CTest, with no testing library download. To run on another supported platform:

```sh
cmake --preset debug -DDRIFT_BUILD_GAME=OFF
cmake --build --preset debug
ctest --preset debug --output-on-failure
```

For a native build/test/graphics exercise with CPU and Metal validation enabled:

```sh
./scripts/validate-macos.sh
```

This builds both presets, runs the sanitized suite, launches a 20-second driving and resize sequence, saves actual Metal frames as PPM images, and records the binary architecture and linked libraries. Results go into `build/native-verification/`. The script is intended for a logged-in desktop session with a usable display. The game can also run the native exercise directly:

```sh
./build/debug/tokyo-drift --smoke-test build/native-captures
```

The native exercise drives toward a wall, reverses, initiates a slide, counter-steers, changes the window through wide and narrow sizes, toggles mute, cycles a camera, and resets twice. It checks finite simulation state and that a collision occurred. Its screenshots and logs support the hands-on checks in [docs/NATIVE_VERIFICATION.md](docs/NATIVE_VERIFICATION.md); automation cannot certify audio quality, control feel, temporal flicker, or physical display migration.

`--mute` starts the game quietly; `--help` prints command-line and keyboard controls.

## Architecture

| Component | Responsibility |
| --- | --- |
| `include/drift/physics.hpp`, `src/physics.cpp` | Headless `drift_physics` static library: four-wheel dynamics, slip/grip, weight transfer, garage collisions, fixed stepping, reset, and interpolation |
| `src/main.cpp` | SDL events, keyboard/controller input, game loop, drift scoring, pause/reset, and native smoke exercise |
| `src/renderer.cpp` | SDL Metal view/layer, runtime MSL compilation, GPU resource lifetime, draw submission, camera, resize, and screenshot capture |
| `src/geometry.cpp` | Procedural RX-7, wheels, garage, signs, floor markings, embedded bitmap-glyph geometry, and HUD layout |
| `src/metal_implementation.cpp` | The single translation unit defining all three metal-cpp private-implementation macros |
| `src/synth.cpp`, `src/audio.cpp` | Dependency-free rotary/tire PCM synthesis and SDL audio device/callback adapter |
| `tests/` | Deterministic simulation, synthesis, and procedural geometry/layout checks |

### Simulation and timing

The accumulator advances at **120 Hz**. Each input frame contributes at most **100 ms**, and the loop allows at most **12 fixed ticks** before discarding excess backlog. Previous and current transforms are interpolated for rendering; yaw and wheel angles take the shortest wrapped path. Pauses and resets clear the accumulator and synchronize both states. Display refresh does not set the physics timestep.

The vehicle uses four tire contact patches, rear-wheel drive, wheel angular velocity, an automatic gearbox, braking bias, and a rear-only handbrake. Longitudinal and lateral load transfer redistribute a conserved `mass * gravity` load. Axle and side loads clamp at zero. A smooth low-speed denominator avoids division-by-zero slip spikes; combined longitudinal/lateral slip shares a finite friction budget with a gradual post-peak loss of grip. The wheel-spin solve is implicit to remain stable at very low speed.

This is a tuned planar driving simulation with visual body roll/pitch. It does not simulate vertical suspension travel, wheel lift, chassis deformation, or a measured RX-7 tire dataset. The recognizable car and driving character are procedurally authored rather than an exact engineering reconstruction.

Pillars use oriented-rectangle versus axis-aligned-rectangle SAT contact detection, including containment, a minimum translation, and normal/tangential impulses with angular response. Perimeter contacts account for the car's orientation. Adaptive substeps bound the car's translation and rotational corner travel under the tested speed range, preventing fast crossings of pillars and walls. These are bounded motion substeps, not an analytical continuous time-of-impact solver.

Replaying the same input per fixed tick is deterministic on the same executable/toolchain. Floating-point math is not claimed to be bit-identical across different compilers or CPU architectures. Physical input events may be sampled on different rendered frames; exact replay should record inputs by physics tick.

Scoring also runs once per physics tick through an allocation-free observer. See [docs/PHYSICS.md](docs/PHYSICS.md) for equations, units, the collision method, and a reproducible counter-steer recovery scenario.

### Rendering and sound

The renderer uses `SDL_Metal_CreateView`, casts the result of `SDL_Metal_GetLayer` to `CA::MetalLayer*`, and assigns a Metal device. Only `metal_implementation.cpp` defines `NS_PRIVATE_IMPLEMENTATION`, `CA_PRIVATE_IMPLEMENTATION`, and `MTL_PRIVATE_IMPLEMENTATION`. All owned source files are `.cpp`/`.hpp`, with no Objective-C++ translation units.

Every render frame has its own autorelease pool. GPU data is protected from CPU reuse while in flight. Resize logic distinguishes the logical SDL window size from the physical Metal drawable size; HUD layout uses logical dimensions while the layer, viewport, and depth attachment use physical pixels. Floor decals and markings use separated depths to avoid coplanar surfaces.

The audio callback synthesizes a two-rotor combustion tone with harmonics, idle modulation, filtered exhaust noise, speed-dependent road noise, and slip-dependent tire squeal. Main-thread telemetry crosses into the audio callback through lock-free atomics. There are no callback allocations or locks, and mute transitions use a short gain ramp.

## Dependencies and offline builds

The native build fetches **SDL2 2.32.10** and a pinned **metal-cpp macOS 15.2 / iOS 18.2** header archive, verifying their SHA-256 hashes. These are build dependencies; the game has no external asset dependencies. SDL2 is statically linked by default. Apple frameworks, libc++, and the OS runtime remain native system dependencies, as expected for a standalone macOS executable.

SDL2's own platform implementation includes C/Objective-C sources. Those belong to the external library; all game and test sources are C++26. Third-party includes are `SYSTEM`, and the project's warning-as-error options are scoped to its own targets.

To use local dependencies:

```sh
cmake --preset release \
  -DMETAL_CPP_ROOT=/absolute/path/to/metal-cpp \
  -DFETCHCONTENT_SOURCE_DIR_SDL2=/absolute/path/to/SDL2-2.32.10
```

Alternatively, `-DDRIFT_USE_SYSTEM_SDL2=ON` finds an installed CMake SDL2 package that supplies `SDL2::SDL2-static`. A shared-only SDL2 installation is deliberately rejected so it cannot quietly add a non-system dylib requirement to the executable.

## Reference documentation

- [Apple: Get started with metal-cpp](https://developer.apple.com/metal/cpp/)
- [SDL2: Metal view](https://wiki.libsdl.org/SDL2/SDL_Metal_CreateView), [layer](https://wiki.libsdl.org/SDL2/SDL_Metal_GetLayer), and [drawable size](https://wiki.libsdl.org/SDL2/SDL_Metal_GetDrawableSize)
- [SDL2: audio device contract](https://wiki.libsdl.org/SDL2/SDL_OpenAudioDevice)
- [CMake: CXX_STANDARD](https://cmake.org/cmake/help/latest/prop_tgt/CXX_STANDARD.html)
- [Apple: Metal API validation](https://developer.apple.com/documentation/xcode/validating-your-apps-metal-api-usage) and [shader validation](https://developer.apple.com/documentation/xcode/validating-your-apps-metal-shader-usage)

Mazda and RX-7 identify the car being depicted; this independent procedural demo is not affiliated with Mazda.
