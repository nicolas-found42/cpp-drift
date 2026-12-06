# RX-7 FD3S — Tokyo Garage Drift

A pure C++26 drifting game set on level B2 of a Tokyo parking garage. Targets Apple Silicon macOS:
SDL2 for the window, input and audio; Metal through Apple's header-only **metal-cpp** for 3D (no
Objective-C++, no `.mm` files). Zero external asset files. The car's wireframe is the Midnight
Club: Los Angeles RX-7 '95 mesh recovered by the owner's [carmodels](https://github.com/nicolas-found42/carmodels)
repo, baked into a C++ header by `tools/glb_bake.py`; its wheels, the garage, paint, signage
(including the 出口 EXIT sign), HUD font, shaders and every sound are generated in code.

## Build and run (macOS, Apple Silicon)

```sh
brew install cmake sdl2          # optional: CMake fetches SDL 2.30 itself if SDL2 is missing
cmake --preset debug -DDRIFT_BUILD_GAME=ON  # ASan + UBSan, -O1 -g
cmake --build --preset debug
ctest --preset debug --output-on-failure
./build/debug/bin/rx7drift       # the sanitized game

cmake --preset release && cmake --build --preset release
./build/release/bin/rx7drift     # -O3 -mcpu=apple-m1 -flto=thin
./build/release/bin/rx7drift --capture ./captures  # headless Metal PPM showcase capture
./build/release/drift_bench      # handling figures per engine map and diff (--csv for a sheet)
./build/release/car_glb car.glb  # our car as a GLB, for the scanner
python3 tools/glb_scan.py RECOVERED.glb --compare car.glb --html compare.html
python3 tools/glb_bake.py RECOVERED.glb game/car_mesh_data.hpp  # bake a donor's wireframe
```

**metal-cpp lookup order:** `-DMETAL_CPP_DIR=…`, then `$METAL_CPP_DIR`, then `third_party/metal-cpp`,
then the Homebrew include dirs. If none has it, CMake downloads Apple's zip, falling back to a
GitHub mirror. If you want `-mcpu=native`, swap it into `CMAKE_CXX_FLAGS_RELEASE` in
`CMakePresets.json`.

**C++26:** CMake 3.25+ sets `CMAKE_CXX_STANDARD 26`, REQUIRED, with extensions OFF. If your CMake
has no C++26 flag for AppleClang (CMake < ~3.30), the project probes the compiler and teaches CMake
`-std=c++2c`. Warnings are errors on all first-party code
(`-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror`). SDL2 and metal-cpp
come in as SYSTEM includes.

## Controls

| Key | Action | Gamepad |
|---|---|---|
| W / Up | throttle | RT |
| S / Down | brake; in auto, hold at a standstill to reverse (in manual, Q from 1st at a standstill selects R) | LT |
| A D / Left Right | steer | left stick |
| Space | handbrake (auto-declutches) | A |
| Left / Right Shift | clutch kick | X |
| Q / E | shift down / up (switches to manual) | LB / RB |
| T | toggle auto / manual | |
| V | cycle rear differential (2-Way LSD / 1.5-Way / OEM Torsen / Spool) | |
| B | engine map: light street tune (~325 PS, default) / factory Series 8 (280 PS, 314 N·m) | |
| R | reset to spawn and wipe the skid marks (the session's BEST is kept) | B |
| M | mute (click-free ramp) | Back |
| C | camera: chase (pulls back with speed) / low / wide / bonnet / TV / orbit | Y |
| L | headlights (animated pop-up pods) | |
| K | cycle factory FD3S paint (Vintage Red / Yellow / Blue / White / Black) | |
| P / Esc | pause (also pauses automatically on focus loss) | Start |
| F | fullscreen | |
| G | telemetry: per-tyre load, grip use and slip angle; LSD torque; steering / countersteer | |
| X | arcade stability assist: resists slip past 35° and caps yaw rate (off by default) | |
| H | hide or show help | |
| Cmd+Q / Ctrl+Q | quit | |
| mouse | the MUTE / RESET / PAUSE / CAMERA buttons under the score | |

**Drifting:** in 1st or 2nd gear, initiate with power-over, a handbrake pull (auto-declutches so
you can stay on throttle), a `Shift` clutch-kick, trail-braking, or a Scandinavian flick. Hold the
angle by modulating throttle and counter-steering (41.3° drift lock with SAT/caster-weighted
self-alignment `VehicleParams::countersteer_assist` and direct analog stick steering). Press `V`
to compare the default 2-Way LSD against 1.5-Way LSD, OEM Torsen T-1, and welded spool.

**Scoring:** the combo grows with slip angle × speed and a multiplier that rises 0.5× every 2 s of
unbroken drift (to 5×). Drifting with 1.5 m or less between the car and a pillar is a **pillar
clip**: the combo and multiplier build 1.65× faster. Touching a wall, pillar or barrier pauses the
score; a hard hit cancels it. Catching the next drift within 1.2 s links it into the same combo;
otherwise it banks into TOTAL. BEST keeps the session's best combo across resets.

**HUD:** score panel with a signed slip gauge (fills toward the side the tail hangs out), a centre
banner (DRIFT / PILLAR CLIP / SCRAPING / LINK IT / banked points), load pads per tyre and a G-ball
above the tachometer, a HANDBRAKE light, and AUDIO OFF when there is no audio device (MUTED is the
`M` key).

## Layout

```
physics/   drift_physics: a headless static library (links only the C++ runtime)
  tire        regularized slip (v_low=0.6 m/s), combined-slip Pacejka with load sensitivity,
              curvature factor E, anisotropic friction ellipse, and pneumatic trail SAT
  vehicle     2nd-order sprung roll/pitch + roll-center split, SAE 950311 lateral carcass
              relaxation, 2x2 stick-slip LSD (2-Way/1.5-Way/Torsen/Spool/Open), decoupled 13B-REW
              sequential twin-turbo + flywheel/clutch kick, 5-speed box, mild Ackermann, 67/33 ABS
  collision   OBB-vs-OBB SAT with 2D Sutherland-Hodgman contact clipping, half-plane walls,
              velocity-thresholded restitution + Coulomb impulses
  garage      B2 level layout (pillars, jersey barriers, walls, paint, lights, spawn) +
              deterministic per-wheel surface_grip_at map matching concrete sheen & parking bays
  simulation  240 Hz step, anti-tunnelling sweep, contact resolution, drift scoring, input shaping
  timestep    integer-exact fixed-step accumulator (frame-delta clamp + step cap)
tests/     zero-dependency harness, 73 cases in 8 CTest suites (incl. car geometry and the HUD)
tools/     drift_bench: 0-100, 400 m, 100-0, free-rev, lift turn-in and held-drift figures
           car_glb: the car as one GLB (carmodels frame: Y-up, facing -Z, +X right)
           glb_scan.py: scans any car GLB (container, parts, materials, textures, wireframe,
           wheelbase, sections) and sets a recovered mesh against ours (--compare, --html)
           glb_bake.py: bakes a carmodels GLB into game/car_mesh_data.hpp (see car_mesh below)
game/      rx7drift executable
  metal_impl.cpp  the only TU defining NS_/CA_/MTL_PRIVATE_IMPLEMENTATION
  renderer        CAMetalLayer from SDL_Metal_GetLayer, 4x memoryless MSAA, reverse-Z Depth32Float,
                  3 frames in flight, offscreen PPM capture, runtime-compiled MSL (shaders.hpp)
  car_mesh_data   the FD3S wireframe, baked: 78k triangles of shell,
                  glass, '95 round tail lamps, bumpers, interior and suspension in the car frame,
                  plus the measured lamp circles, headlamp lens, hinge and exhaust mouths
  car_mesh        unpacks that wireframe with vertex colours for the game's materials (RHD-mirrored
                  interior, one pop-up pod the renderer mirrors), and builds the procedural 17"
                  Spirit R BBS wheels, 314 mm rotors, Spirit R calipers and the shadow quad
  meshgen         Tokyo B2F garage (troffers, HVAC ducts, grates, convex mirrors, JIS exit
                  signage) and decals
  hud             5x7 bitmap-font HUD laid out in rects (bounds- and overlap-tested at 17 sizes,
                  hit-tested for clicks), integer-scaled from the drawable's pixel size
  audio           SDL audio callback: two-rotor pulse synthesis, exhaust resonances, overrun pops,
                  limiter, sequential-turbo whistle and blow-off, tyre screech, impact thuds
  camera          chase, low, wide, bonnet, TV and orbit rig; chase cameras clip their sight
                  line in front of pillars
  effects         slide analysis, skid marks, tyre smoke, exhaust flames
  main            loop, input, per-frame NS::AutoreleasePool
```

**Frame loop:** measured frame time, in integer ns, goes into `FixedStepClock`. Deltas are capped
at 100 ms and steps at 24 per frame, so hitches never cause a spiral of death. The loop runs
`n × 1/240 s` physics steps, then renders `interpolate(previous, current, alpha)`. Step counts per
simulated second are exact at 60, 90, 120 and 144 Hz, so physics is bit-identical on 60 Hz and
120 Hz ProMotion panels (tested).

**Against flicker and z-fighting:** the renderer uses infinite reverse-Z with a Depth32Float
buffer cleared to 0 and `GREATER` compare. Each floor-paint colour sits on its own 1.5 mm layer;
skids, shadow and smoke are drawn depth-tested without depth writes. Beams are staggered so their
faces never share a plane, and fixtures hang below the beams. Rendering is double-sided with
camera-facing normals, so a winding mistake can't make a face vanish. Buffers are triple-buffered
with explicit waits, so the CPU never overwrites geometry the GPU is still reading.

**Window scaling:** drawable size comes from `SDL_Metal_GetDrawableSize` every frame. The layer's
`drawableSize` and the depth texture are rebuilt on change, which covers resizes, fullscreen, and
moving between Retina and non-Retina displays. The HUD's integer font scale is
`min(h/300, w/330)`, so its physical size stays the same on 1x and 2x displays, and it wraps or
shrinks in narrow windows.

## Verification status

**Verified in a Linux CI-style environment (Clang 18, prior baseline):**
- The 6 physics CTest suites (42 cases) passed with ASan + UBSan and zero sanitizer diagnostics on
  both the native C++26 flag and the forced `-std=c++2c` fallback (`geometry` adds 3 more headless
  mesh-invariant cases that link only `drift_physics` and `game/meshgen.cpp`).
- Every game TU (`main`, `renderer`, `metal_impl`, `meshgen`, `hud`, `audio`) type-checked under
  the full `-Werror` set against metal-cpp and SDL 2.30 headers with stubbed Apple C headers.
- Procedural meshes and the HUD were software-rasterized at 2560×1440, 1280×720, 560×900 and
  400×300, and the audio synthesizer was verified offline for firing frequency, bounds, and mute.

**Verified on Apple Silicon:** both Debug (ASan + UBSan) and Release (ThinLTO) builds compile with
zero warnings under full `-Werror` and link against Metal, QuartzCore, Foundation, and SDL2; all
**10 of 10 CTest suites (73 cases and the two tool checks)** pass in Debug and Release; `glb_scan`
measures the baked car against its donor GLB at 1 mm mean surface deviation with every section
within 4 mm; the embedded MSL shaders compile
cleanly on the local Metal device; and headless 4× memoryless MSAA Metal captures (`--capture`)
render all 5 factory paints, pop-up states, reverse/brake lighting, and desktop/portrait/tiny HUD
layouts (including boost bar, active differential readout and the telemetry overlay) cleanly. Live
interactive keyboard/gamepad steering, audio playback, and windowed display presentation remain
unverified in this headless pass.
