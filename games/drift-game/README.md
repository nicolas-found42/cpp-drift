# Tokyo RX-7 Drift (C++17 + Raylib 5.5)

A playable 3D drifting game set inside a midnight Tokyo concrete parking garage, starring a **Mazda RX-7 (FD3S)** with dynamic weight transfer, controllable slides, procedural 13B-REW rotary & tire screech audio, and a responsive HUD.

This is the Raylib project from [game-code.md](../source-markdown/game-code.md).

## Controls

| Key / Input | Action |
| :--- | :--- |
| `W` / `Up` | Throttle |
| `S` / `Down` | Brake / Reverse |
| `A` / `D` or `Left` / `Right` | Steer / Countersteer |
| `Space` | Handbrake (initiate tight slides) |
| `R` | Instant restart at garage launch bay |
| `C` | Cycle camera (Chase / Low Drift / Hood) |
| `M` or click `[M]` HUD pill | Mute / Unmute procedural audio |
| `Esc` | Quit |

## Build Instructions

Requires **CMake 3.16+** and a **C++17 compiler** (GCC, Clang, or MSVC). CMake uses a compatible local Raylib installation when available and downloads Raylib 5.5 via `FetchContent` for a fresh build without Raylib.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release

```

### Run the Game

* **Linux / macOS:** `./build/tokyo_rx7_drift`
* **Windows:** `.\build\Release\tokyo_rx7_drift.exe`

### Run Automated Verification Tests

```bash
ctest --test-dir build --output-on-failure
# or directly:
./build/rx7_drift_tests

```

To build and test the core without Raylib, use a separate build directory.

```sh
cmake -S . -B build/headless -DDRIFT_BUILD_GAME=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/headless --config Release
ctest --test-dir build/headless -C Release --output-on-failure
```

## Architecture Highlights

* **Weight Transfer & Controllable Drift (`src/car_physics.cpp`):** 50:50 static RX-7 balance with longitudinal (dive/squat) and lateral (roll) load transfer feeding both Pacejka-inspired front/rear tire slip forces and a damped spring-damper chassis attitude solver.
* **Tokyo Parking Garage (`src/garage.cpp`):** 92 m × 64 m concrete deck with 8 structural hazard-striped pillars, 2 median islands, open night-skyline parapets, overhead fluorescent lighting, and iterative 8-point OBB-vs-AABB collision resolution.
* **Procedural 13B-REW Rotary & Tire Audio (`src/audio_synth.cpp`):** Real-time 44.1 kHz lock-free synthesizer modeling dual-rotor firing harmonics, ported idle lope, twin-turbo spool whine, lift-off blow-off valve flutter, dual-bandpass rubber-on-concrete tire screech, impact thuds, and click-free mute ramping.
* **Responsive HUD & Anti-Z-Fighting (`src/hud_layout.cpp`, `src/renderer.cpp`):** Viewport-adaptive layout down to `420×320` with zero panel overlap, strict vertical layer separation (`FLOOR_Y = 0.000`, `MARKING_Y = 0.014`, `SKID_Y = 0.026`), tight depth clip planes (`0.25..320.0`), 4× MSAA, and 120 Hz fixed-timestep physics.
