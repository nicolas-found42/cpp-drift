# Validation record

## Apple Silicon validation

The Release app linked for arm64 with Apple Clang 21 and CMake 4.4.4. All five CTest groups passed in both the native and headless builds. The embedded MSL compiled on the local Metal device.

The Release executable completed `--smoke-test --mute` with dummy audio. It presented 2,141 frames and exercised steering, wall and pillar impacts, reset, and window resizing.

## Linux validation

| Check | Result | Evidence / scope |
| --- | --- | --- |
| Required C++26 compiler mode | PASS | CMake's actual compile probe accepted GCC 14.2.0 `-std=c++26`; `__cplusplus` is newer than C++23 |
| Debug headless configuration and build | PASS | `cmake --preset debug -DDRIFT_BUILD_GAME=OFF`, then `cmake --build --preset debug` |
| All requested warnings treated as errors | PASS | Physics, tests, DSP, and procedural geometry compiled with the full warning policy |
| Independent Clang syntax audit | PASS | Clang 19.1.7, `-std=c++2c`, full warning policy; main, SDL audio wrapper, DSP, physics, geometry, and both test sources |
| Weight transfer | PASS | Static axle distribution, acceleration/braking moments, lateral transfer, dynamic response, nonnegative finite loads, total-load conservation |
| Tire mechanics and controllable drift | PASS | Slip definitions, zero-speed behavior, combined saturation, post-peak grip, launch/brake/reverse, physical drift initiation and countersteer/unwind recovery |
| Pillar and perimeter collision math | PASS | Oriented SAT, minimum translation, all walls, corner separation, high-speed/rotational anti-tunneling, dissipative angular impulse, reset |
| Fixed-step determinism | PASS | Repeated input replay, 60/120 Hz and jittered frame sequences, interpolation, 0.1-second stall cap, accumulator reset |
| Portable audio checks | PASS | Finite bounded output, deterministic synthesis, silence/fades, tire contribution, stereo separation, invalid-input handling |
| Portable mesh / projection / HUD checks | PASS | Finite geometry, unit normals, Metal depth convention, narrow/short/wide layouts, button hitboxes, projected car clear of HUD |
| Static Metal API and lifetime review | REVIEWED | Calls compared with actual pinned metal-cpp headers; completion ownership, buffer reuse, resize, pools, and teardown reviewed |
| CPU geometry/layout previews | REVIEWED | Actual procedural vertices and camera matrices with a simple CPU shader; caught and corrected car/HUD overlap, mirrored plate, and wall-sign overlap |

The final headless CTest run contains **5 groups and 30 cases**: 20 physics cases
and 10 presentation/DSP cases. Every group passed. See the captured output in
[docs/validation/ctest-linux.txt](docs/validation/ctest-linux.txt) and individual
case output in [docs/validation/ctest-details-linux.txt](docs/validation/ctest-details-linux.txt).
The Clang audit's exact command and scope are in
[docs/validation/clang-syntax-linux.txt](docs/validation/clang-syntax-linux.txt).

### Sanitizer execution details

The debug build uses these flags on compile and link:

```text
-O1 -g -fno-omit-frame-pointer
-fsanitize=address,undefined -fno-sanitize-recover=all
```

An initial invocation of `ctest --preset debug --output-on-failure` stopped at
LeakSanitizer's host restriction:

```text
LeakSanitizer does not work under ptrace (strace, gdb, etc)
```

The completed run therefore used:

```sh
ASAN_OPTIONS=detect_leaks=0 ctest --preset debug --output-on-failure
```

**AddressSanitizer and UndefinedBehaviorSanitizer remained enabled and reported
zero diagnostics.** Only leak scanning was disabled for that Linux invocation.
The delivered preset inherits explicit host options, enforces failure on
sanitizer errors, and does not globally disable leak scanning. The normal Mac
instructions remain `ctest --preset debug --output-on-failure`.

### Limits of the Linux checks

- The release preset was configured and its portable targets compiled on Linux.
  Apple CPU flags, ThinLTO linking, native frameworks, and static SDL2 linkage
  are covered by the native macOS build described above.
- Clang syntax checking used the real SDL2 headers but did not compile the Metal
  implementation against an Apple SDK. API inspection is not a Mac build.
- CPU previews used the actual mesh/HUD data but a simplified CPU shader. They
  do not validate Metal shader compilation, GPU behavior, MSAA, lighting,
  presentation timing, sound playback, Retina transitions, or flicker.
- Replay tests establish determinism for the same controls, simulation time,
  and executable. They do not promise bitwise identical floating-point output
  across CPU architectures, standard libraries, or compiler versions.
- Anti-tunneling tests include 220 m/s against a 16 cm pillar, 180 m/s against a
  wall, a glancing impact, and a rotating corner sweep. They do not claim
  arbitrary unbounded velocities or invalid geometry configurations.

## Apple Silicon verification procedure

The Release smoke run covered the automated integration sequence. Use these steps for a Debug run and hands-on driving, display, and audio checks.

### 1. Build, CTest, and automated integration

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug --output-on-failure
bash scripts/validate-macos.sh
```

If the compiler rejects C++26 mode, select a suitable AppleClang or Homebrew LLVM
compiler as described in `BUILDING.md`. A compiler rejection is preferable to
silently changing the requested standard.

The validation script runs an 18-second foreground integration sequence at
1280 × 800, 380 × 720, and 320 × 360 logical window sizes. It exercises steering,
the window resize path, runtime shader compilation, wall/pillar impacts, reset,
reverse, final GPU completion, and shutdown. Keep the game focused; focus loss
or pausing deliberately fails an unattended smoke run. Success verifies those
paths executed without the errors it checks; it does not certify visual quality.

### 2. Interactive driving under sanitizers

Run the debug executable without `--smoke-test` and check:

- [ ] W and S accelerate, brake, and reverse without low-speed shaking or creeping.
- [ ] A and D turn in the expected direction; release smoothly centers steering.
- [ ] Throttle plus a brief handbrake input produces a controllable slide.
- [ ] Countersteer and unwinding recover a slide without an artificial heading snap.
- [ ] Acceleration, braking, and cornering visibly shift body pitch/roll and tire loads.
- [ ] Head-on and glancing pillar impacts separate the car without tunneling or trapping it.
- [ ] All four perimeter barriers stop the car; corners do not pin or eject it.
- [ ] R resets after a spin or impact; pose, speed, wheel motion, score, skids, and camera reset cleanly.
- [ ] M and the mute button silence the engine and tires; unmute has no click or stuck audio.
- [ ] Pause/focus loss stops the simulation and fades audio; resume has no accumulated catch-up burst.
- [ ] No ASan/UBSan diagnostics appear during interaction or shutdown.

### 3. Window, drawable, and display matrix

| Window / display | Check |
| --- | --- |
| 1280 × 800 at 1× | Whole car visible; speed, RPM, gear, score, loads, buttons, and help legible |
| 380 × 720 portrait | Buttons remain clickable; car fits horizontally; no text crops |
| 320 × 360 minimum | Car remains above the speed panel and below top controls; help fits |
| 700 × 500 and 1000 × 640 | Short-window layout leaves enough driving view |
| 1440 × 900 at Retina 2× | Sharp HUD geometry; drawable/depth/MSAA dimensions match actual pixel backing |
| Live resize while driving | No stretched stale frame, mismatched depth attachment, crash, or stuck input |
| Move between 1× and 2× displays | Drawable changes immediately; logical hitboxes remain aligned |
| 60 Hz and 120 Hz ProMotion | Similar control response and motion; interpolation remains smooth |
| Minimize / restore / focus loss | No render loop spin, stale large delta, resource error, or catch-up lurch |

SDL mouse coordinates are in logical points. The renderer separately queries
`SDL_Metal_GetDrawableSize`, updates the layer, then uses the returned texture's
actual dimensions for the viewport and render targets. The matrix above checks
that this intended behavior holds on real displays.

### 4. Visual and sound inspection

- [ ] Slowly pan/move past parking lines, arrows, text, skids, pillar bands,
  headlights, glass, and body panels; inspect for z-fighting or shimmering.
- [ ] Observe the car at both camera distances and near pillars/walls; inspect
  for camera penetration or sudden clipping.
- [ ] Inspect floor reflections and distant geometry in motion for excessive aliasing.
- [ ] Check that the separate HUD pass remains stable over the 3D scene.
- [ ] Listen through idle, acceleration, rev limiting, slides, pause, reset,
  and mute; assess rotary character, tire audibility, latency, and clicks.
- [ ] Check long play and repeated resize/reset cycles for memory growth using
  appropriate native tools if investigating an observed resource issue.

### 5. Standalone release

```sh
cmake --preset release
cmake --build --preset release
lipo -archs build/release/tokyo_drift.app/Contents/MacOS/tokyo_drift
otool -L build/release/tokyo_drift.app/Contents/MacOS/tokyo_drift
```

- [ ] Architecture is `arm64` only.
- [ ] No external SDL2 dylib or runtime asset directory is required.
- [ ] Copy the `.app` to another location and launch it successfully.
- [ ] Verify the release build's `-O3`, Apple CPU target, and ThinLTO flags in its compile/link commands.

The included macOS CI workflow is ready for a repository but was not submitted
or executed during this delivery.
