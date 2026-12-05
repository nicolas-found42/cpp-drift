# Validation results

## Apple Silicon validation

The Release build linked for arm64 with Apple Clang 21 and CMake 4.4.4. All 24 CTest cases passed in both the native and headless builds. The embedded MSL compiled on the local Metal device.

The Release executable completed `--smoke-test` with dummy audio. It captured five frames, observed two collisions, verified finite physics state, cycled the camera, and completed two resets.

## Linux sanitizer results

**24 / 24 CTest cases passed with zero AddressSanitizer or UndefinedBehaviorSanitizer diagnostics in the successful final run.**

The original tests ran on **Linux x86_64**, using **Clang 19.1.7**, **CMake 4.5.1**, the project's **debug preset**, and C++26 mode.

The exact test command was:

```sh
ASAN_OPTIONS=detect_leaks=0 ctest --preset debug --output-on-failure
```

The configured test preset adds `halt_on_error=1:abort_on_error=1` for ASan and `halt_on_error=1:print_stacktrace=1` for UBSan. All first-party compiled targets use:

```text
-std=c++26
-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror
-O1 -g -fno-omit-frame-pointer
-fsanitize=address,undefined -fno-sanitize-recover=all
```

**Leak detection was not tested.** This environment runs processes under a tracing supervisor, which causes LeakSanitizer to stop with its `ptrace` incompatibility error. Only leak detection was disabled for the successful run. Address and undefined-behavior instrumentation remained enabled. Do not copy this host workaround to a normal Mac run unless its environment independently requires it.

## Test coverage

| Area | Executed checks |
| --- | --- |
| Normal loads | Static distribution; acceleration shifts load rearward; braking shifts it forward; left/right cornering loads the outside pair; conservation of total `mass * gravity`; extreme and nonfinite accelerations; no negative or nonfinite loads |
| Integrated body response | Causal acceleration/braking pitch; mirrored cornering acceleration, outside loads, and outward visual roll |
| Tire slip | Longitudinal/lateral sign; free rolling; zero speed; smooth low-speed behavior; finite outputs; combined friction budget; peak grip followed by a smooth sliding-grip reduction |
| Drifting | Initiate a slide through actual acceleration, steering, and handbrake use; release and counter-steer; remain moving above 8 m/s; materially outperform a continued-turn-in negative control |
| Pillars | Rotated car detection, misses, minimum translation, containment, thin-pillar high-speed interception, post-impact separation |
| Perimeter | Oriented wall contacts, high-speed impacts, oblique impulse deflection, separation, and reduced impact energy |
| Camera collision | Known pillar obstruction, diagonal boom intersection, clear/stationary boom, nearest blocker independent of ordering, perimeter clearance |
| Reset | Spawn, zero motion, steering, wheel spin, tire slip, angular state, accumulator, tick/collision counters, synchronized interpolated pose, obstacle clearance |
| Timing | Same state and per-tick observer outputs for 60/120 Hz render schedules; fixed-step bounds; stalled/invalid frame deltas; deterministic replay; shortest-arc interpolation |
| Audio synthesis | Deterministic finite stereo samples; amplitude limit; startup ramp; mute/unmute ramps; invalid telemetry; empty and odd-size buffers; multiple sample rates |
| Presentation geometry | Nonempty finite meshes and unit normals for garage/car/wheels/shadow; 20 HUD state/size combinations; viewport bounds; help/footer separation; Metal 0-to-1 depth; positive steering projects right |

The HUD combinations use **360×420, 420×760, 720×420, 960×600, and 1440×900** logical sizes, with help on/off and paused/unpaused states. Large scores, reverse gear, muted/unavailable audio, high RPM, and slip telemetry exercise the layout.

## Other executed checks

- Debug and optimized release **headless** builds completed without first-party warnings. The release build exercised `-O3` on Linux; it did not exercise the native Apple `-mcpu` or ThinLTO link.
- `src/main.cpp`, `src/audio.cpp`, and `src/synth.cpp` passed Clang C++26 syntax checking with every requested warning flag and actual SDL2 headers. This is not a native link or audio-device runtime check.
- `scripts/validate-macos.sh` passed `bash -n`.
- The three metal-cpp private-implementation macros appear in exactly one first-party translation unit.
- First-party source contains no `.m`/`.mm` files, external game assets, or `.metallib` shader binaries.
- The pinned SDL2 and metal-cpp download hashes were verified. Renderer API names were audited against the actual pinned metal-cpp 15.2 headers.
- The generated HUD was rasterized directly for layout inspection. The real scene geometry was also inspected through a temporary software-GL diagnostic with a translated shader. These diagnostics were used to identify layout, handedness, and sign-orientation problems. **They are not native Metal screenshots and do not validate MSL compilation or Apple GPU behavior.** The diagnostic renderer is not part of the delivered game.

## Defects caught and corrected

The implementation/review loop corrected:

1. Help/footer and help/combo overlap at short window heights.
2. A conventional camera handedness that would have displayed positive/right steering as a left turn.
3. Chase-camera penetration into a pillar at an otherwise valid car position.
4. Three `CA::MetalLayer` setters absent from the pinned C++ wrapper.
5. Duplicate coplanar wheel-hub geometry.
6. A possible startup sound before the first `--mute` snapshot arrived.
7. Scoring updated at the render cadence instead of once per fixed physics tick.
8. Excess high-frequency floor grain and unfiltered thin seams that could shimmer at a distance.

The successful test run applies to the corrected source in this archive.

## Remaining native checks

| Check | Status |
| --- | --- |
| Compile/link the native Debug game with the macOS SDK | **Not run** |
| Execute Metal commands with API and shader validation | **Not run** |
| Interactive keyboard/controller steering, collisions, and reset | **Not run** |
| Hear synthesized engine/tires and mute transitions through SDL | **Not run** |
| Inspect the HUD and presentation across window sizes | **Not run** |
| Move between Retina and non-Retina displays | **Not run** |
| Assess presentation at 60 Hz and 120 Hz/ProMotion | **Not run** |
| Observe temporal flicker, z-fighting, and motion artifacts | **Not run** |

The source includes the full native procedure and a real Metal smoke-test mode. Run:

```sh
./scripts/validate-macos.sh
```

Then complete [docs/NATIVE_VERIFICATION.md](docs/NATIVE_VERIFICATION.md). The native script enables CPU sanitizers plus Metal API/shader validation, captures five actual frames, exercises a wall impact, reverses, steers, resizes, mutes, changes camera, resets, and verifies that captures were produced. It does not substitute for human observation of sound, handling, or motion artifacts.

## Evidence files

- `validation/ctest-console.log`: successful final CTest console output.
- `validation/ctest-debug.log`: final per-test CTest records.
- `validation/build-facts.json`: host, compiler, flags, coverage, and explicit native limitations.
- `validation/build-commands.txt`: actual headless compilation and link commands.
- `validation/debug-build.log`, `validation/release-build.log`: final build outputs.
- `validation/sdl-syntax.log`, `validation/script-syntax.log`: syntax-check commands and results.
- `validation/cmake-configure.yaml`: recorded toolchain/probe diagnostics.

Absolute paths inside these evidence files belong to the authoring environment. Build from the source directory using the checked-in presets on your Mac; the project itself contains no dependency on those paths.
