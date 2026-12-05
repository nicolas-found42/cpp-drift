# TOKYO // ROTARY

A procedural Mazda RX-7 FD drifting game inside a Tokyo parking garage, written
in **C++26** for **arm64 Apple Silicon macOS**. SDL2 provides the window, input,
and audio device. Apple's **metal-cpp** wrapper drives Metal directly from `.cpp`
files. The garage, car, lettering, lights, materials, instruments, engine, and
tire sounds are generated in code.

## Build and play

Install Xcode Command Line Tools, CMake 3.28 or newer, Ninja, and a Clang compiler
that supports C++26 mode. From this directory:

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug --output-on-failure
./build/debug/tokyo_drift.app/Contents/MacOS/tokyo_drift
```

For the optimized standalone release:

```sh
cmake --preset release
cmake --build --preset release
open build/release/tokyo_drift.app
```

The first macOS build fetches checksum-pinned SDL2 source and Apple's metal-cpp
headers. SDL2 is linked statically. The release `.app` contains the native
executable and its application metadata; the game needs no model, texture,
font, audio, or `.metallib` files at runtime. The executable also runs directly
from Terminal. See [BUILDING.md](BUILDING.md) for compiler selection, offline
dependencies, sanitizer flags, CPU options, and the exact binary path.

The Apple Silicon release build, all five CTest groups, and the native
integration smoke run passed. The smoke run presented 2,141 frames while
exercising steering, impacts, reset, and window resizing.
[Validation record](VALIDATION.md)

## Controls

| Input | Action |
| --- | --- |
| W / Up | Accelerate; brake first when moving backward |
| S / Down | Brake, then reverse once nearly stopped |
| A/D / Left/Right | Steer |
| Space | Rear handbrake |
| R | Reset position, motion, suspension, score, camera, and skid trails |
| M | Mute/unmute with a short audio fade |
| P / Escape | Pause/resume |
| C | Switch between chase and wider garage cameras |
| F1 | Show/hide the driving help |
| Cmd+Q / Ctrl+Q | Quit |

The reset, mute, pause, and camera controls are also clickable. Losing focus
pauses the simulation and releases held keys. The window is resizable down to
320 × 360 logical points. HUD layout uses logical coordinates; Metal render
targets use the current drawable's pixel dimensions.

Start in the clear central lane, build speed, turn, and briefly tap Space to
initiate a slide. Countersteer as the rear steps out, ease off the throttle, and
unwind the steering as the car straightens. Holding opposite lock indefinitely
can start a slide in the other direction. The load display on wide windows shows
how the four tire loads change under acceleration, braking, and cornering.

## What is implemented

### Vehicle dynamics

The headless `drift_physics` static library integrates four independently rotating
wheels. It computes each tire's local contact velocity from body translation,
yaw, axle position, and front steering. Longitudinal slip and lateral slip angle
feed a combined-slip force law: grip rises to a peak, then falls smoothly toward
80% sliding grip. The force vector stays within one friction circle, so a driven
or locked rear tire has less lateral capacity available.

Longitudinal and lateral acceleration shift wheel loads using the center-of-mass
height, wheelbase, and track. Extreme loads are clamped to nonnegative values and
renormalized to conserve the vehicle's total normal load. Filtered acceleration
drives damped pitch and roll for visible suspension response. A five-speed
automatic driveline, reverse, torque curve, rev limiter, front/rear brake bias,
rear handbrake, and limited-slip coupling provide the driving controls.

The model is a tuned planar driving simulation with suspension visualization.
It does not claim measured Mazda tire data or a full vertical suspension solver.
All tuning is in `Config` and the dynamics implementation.

### Fixed stepping and collisions

`FixedStepper` runs at 120 Hz. Each display frame clamps elapsed time to 0.1 s,
performs at most 12 fixed steps, and retains the previous/current states for
interpolation. Heading and wheel angles interpolate across the shortest arc.
Rendering at 60, 120, or intermediate/jittered refresh intervals does not change
the physics result for the same sampled control sequence and elapsed simulation
time. Cross-toolchain bitwise identity is not promised for floating-point math.

Tire integration uses smaller deterministic microsteps within a fixed tick.
The collision step also limits support-point travel, including rotation, to
12 cm per query within the tested operating range. SAT detects the oriented car
against rectangular pillars; the perimeter uses the rotated car's support
extents. Minimum translation separation removes penetration. Normal and tangent
impulses include the contact's moment arm, allowing deflection and rotation from
glancing impacts. The same garage data defines visual pillars and colliders.

### Metal presentation

`SDL_Metal_CreateView` supplies the view. `SDL_Metal_GetLayer` is cast to
`CA::MetalLayer*`; there is no Objective-C++ bridge. The private implementation
macros live only in `src/metal_implementation.cpp`. Scoped autorelease pools
surround Metal initialization, every rendered frame, completion, and teardown.

The renderer compiles MSL strings at startup. It uses a depth-tested MSAA scene
pass, a separate depthless HUD pass, three reusable vertex-buffer slots, and
explicit checks of completed GPU work. A slot is never written while a prior
command buffer can still read it. Drawable pixel changes recreate depth/MSAA
targets after outstanding work completes. Minimized windows and missing
drawables are skipped safely.

The vermillion FD-style body is built from a curved loft with wheel arches,
glass, raised headlights, a rear wing, mirrors, lights, and rotating five-spoke
wheels. The garage includes concrete structure, striped pillars, beams, pipes,
parking bays, directional markings, signs, and a procedural skyline. Lighting
includes overhead fixtures, headlight cones, material roughness, fog, and
analytical floor reflections. Floor details have explicit height offsets;
reflections use shader derivatives to reduce aliasing. These measures are
implemented, but real-GPU flicker assessment remains a Mac validation task.

### Synthesized sound

`Synthesizer` is portable, allocation-free stereo DSP. It generates a two-rotor
combustion pulse train, harmonics, idle modulation, intake whine, filtered exhaust
noise, and tire squeal driven by slip. Short feedback delays suggest a concrete
garage. Parameters and mute gain are smoothed; a limiter bounds the samples.

The SDL callback owns DSP state. The game copies a small parameter structure
under SDL's audio-device lock. The device remains paused until the first update,
so `--mute` cannot leak an initial unmuted buffer. Device failure leaves the game
playable and displays an audio-unavailable message.

## Project map

| File / target | Responsibility |
| --- | --- |
| `include/drift/physics.hpp`, `src/physics.cpp` | Dynamics, tire mechanics, garage collision math, reset, interpolation, accumulator |
| `drift_physics` | Headless C++26 static library with no SDL/Metal/framework dependency |
| `tests/physics_tests.cpp`, `drift_tests` | Zero-dependency physics tests, grouped by CTest |
| `src/main.cpp` | SDL events, keyboard/mouse controls, fixed loop, pause/reset, integration smoke sequence |
| `src/renderer.cpp` | Metal resources, frame ownership, drawable sizing, camera, rendering |
| `src/metal_implementation.cpp` | The one metal-cpp private implementation translation unit |
| `src/shaders.hpp` | Embedded runtime-compiled MSL |
| `src/render_geometry.cpp` | Procedural geometry, in-code lettering, camera matrices, HUD and hitboxes |
| `include/drift/synth.hpp`, `src/synth.cpp` | Portable rotary/tire audio synthesis |
| `src/audio.cpp` | SDL audio device and synchronized callback wrapper |
| `tests/presentation_tests.cpp` | DSP, procedural mesh, projection, HUD bounds and hitbox checks |
| `CMakeLists.txt`, `CMakePresets.json`, `cmake/` | Required C++26, strict warnings, static SDL2, frameworks, sanitizers, ThinLTO, Retina metadata |
| `scripts/validate-macos.sh` | Build, CTest, architecture check, and foreground integration smoke run |
| `.github/workflows/macos.yml` | Optional Apple Silicon debug/release CI workflow; not run for this delivery |

## Mac integration smoke run

```sh
./build/debug/tokyo_drift.app/Contents/MacOS/tokyo_drift --smoke-test --mute
```

Keep the window in front during the 18-second sequence. It accelerates and
steers, resizes the actual window, injects wall and pillar approaches, verifies
collision counters and reset state, returns to the original window size, drains
the Metal queue, and exits with a nonzero status on an observed error. It cannot
judge the look or feel of the game. Use the human checks in `VALIDATION.md` for
audio quality, responsive controls, monitor changes, flicker, and z-fighting.
