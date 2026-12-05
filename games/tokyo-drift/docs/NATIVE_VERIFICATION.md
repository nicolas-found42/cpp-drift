# Native Apple Silicon verification

**Status at delivery: pending.** The authoring environment is Linux x86_64 and has no Apple SDK, native Metal device, or macOS window server. The following steps are reproducible acceptance checks, not a record of tests already performed on a Mac.

## 1. Build and automated checks

Run from a Terminal session on an Apple Silicon Mac:

```sh
./scripts/validate-macos.sh
```

Expected results:

- Both presets configure and build without first-party warnings.
- `ctest --preset debug --output-on-failure` reports every test passed.
- The native debug process exits successfully with no ASan/UBSan or Metal validation error.
- The smoke-test log records a nonzero collision count, finite states, and clean reset observations.
- Five PPM captures show the actual game at the exercised sizes.
- `file` and `lipo` confirm an arm64 executable; `otool -L` shows native system libraries/frameworks and no external SDL dylib.

Keep the generated logs. If native configuration fails the C++26 feature probe, select a compiler that supports the mode; do not lower `CMAKE_CXX_STANDARD`.

## 2. Steering, drift, collision, and reset

Launch the sanitized build with both CPU and GPU diagnostics:

```sh
ASAN_OPTIONS=halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
MTL_DEBUG_LAYER=1 \
MTL_SHADER_VALIDATION=1 \
MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
  ./build/debug/tokyo-drift
```

| Exercise | Observable acceptance criterion |
| --- | --- |
| Accelerate down the center aisle | Car moves forward, rear loading increases, engine pitch and speed rise, and gearbox changes are visible/audible |
| Brake from speed | Car slows predictably and the body pitches forward without a low-speed oscillation |
| Turn left and right | Steering direction matches input; front wheels turn; lateral weight transfer and visual roll follow the corner |
| Tap handbrake while turning | Rear grip breaks progressively; release plus counter-steer can recover while still moving |
| Hold steering at very low speed | No sudden large displacement, rotation, NaN state, or audio spike |
| Hit a pillar at an oblique angle | Car separates from the oriented contact, deflects/slides, and remains controllable |
| Hit each perimeter wall and a corner | Car stays inside the physical perimeter; no tunneling or permanent embedding |
| Press R during a slide and after a collision | Car returns to the clear spawn, motion/steering reset, no interpolation streak or residual skid bridge |
| Press P, switch apps, return, resume | Simulation does not catch up the paused time; focus loss pauses safely |
| Hold Shift+W / controller reverse | Moving forward first brakes; reverse engages without instantly flipping velocity |
| Mute/unmute repeatedly | Sound fades promptly without a click; engine and tire phase resume normally |
| Unplug a controller | Keyboard remains usable and the application keeps running |

Record control feel separately from numerical test success. The simulator is tuned for accessible drifting; subjective handling cannot be established from the headless assertions alone.

## 3. Narrow windows, high DPI, and ProMotion

Check 1280×800, 960×600, 420×760, and the minimum 360×420 logical window size. Resize continuously while driving and while paused. The speed, RPM, score, mute/pause state, and displayed controls must remain readable and within the window. Help can be toggled with H.

On a Retina display, verify that the drawable pixel size is larger than the logical window size while the HUD keeps the same apparent size. Move the window to a non-Retina display and back. The depth attachment, viewport, and drawable must resize together without stretching, stale black edges, clipping, or a one-frame return to the old resolution.

Where hardware permits, repeat at a fixed 60 Hz setting and at a 120 Hz/ProMotion setting. Equal per-tick replay is covered by headless tests; this hands-on check assesses presentation smoothness and input feel. Do not infer 120 Hz presentation from the physics update rate or from one averaged FPS reading.

Minimize and restore the window. The renderer must tolerate unavailable drawables and resume cleanly. Repeatedly change size and display while Metal API validation is enabled.

## 4. Temporal and geometric artifacts

Inspect the floor, parking stripes, decals, pillar bands, signs, car glass, light housings, wheels, and shadow at close range and from all cameras. Watch while moving slowly, drifting, and stopping. Look for alternating coplanar triangles, unstable depth ordering, flickering lines, shadow shimmering, backface gaps, and a displaced HUD during resize.

Still screenshots can show layout and geometry defects but cannot prove the absence of temporal flicker. Record a short native screen capture or observe several runs at both refresh rates. Review the generated PPM frames at full resolution; macOS Preview or an image viewer supporting PPM can open them.

## Result record

Fill in after performing the native checks:

| Field | Result |
| --- | --- |
| Mac / chip / RAM | Pending |
| macOS / SDK / compiler / CMake | Pending |
| Debug compile and CTest | Pending |
| Release compile / arm64 / standalone dependencies | Pending |
| ASan / UBSan / Metal API / shader diagnostics | Pending |
| Keyboard/controller steering and drift recovery | Pending |
| Wall/pillar contact and reset | Pending |
| Narrow/resized logical sizes | Pending |
| Retina ↔ non-Retina transition | Pending |
| 60 Hz and 120 Hz presentation | Pending |
| Flicker / z-fighting observations | Pending |
| Audio and mute perception | Pending |

Attach the log files and observed failures to this record. Do not change a pending result to pass solely because the corresponding code path or headless test exists.
