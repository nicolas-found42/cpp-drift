# Drift Garage

Six native C++ drifting games built around the RX-7 and an underground parking garage. Pick a game from the local launcher, then compare how each project handles weight transfer, tire slip, collisions, camera work and rotary-engine audio.

![Drift Garage local launcher with six illustrated game covers and play controls](docs/media/drift-garage.png)

[Quick start](#quick-start) · [Projects](#projects) · [Learn](#learn) · [Guides](#guides) · [Reference](#reference)

## Quick start

### Play from the hub on Apple Silicon

You’ll build **Drift Game**, open the hub from disk, and launch the game from its cover. Start with an Apple Silicon Mac, the Xcode command-line tools and CMake. Install CMake with Homebrew using `brew install cmake` if needed. The first build may download Raylib.

```bash
git clone https://github.com/nicolas-found42/cpp-drift.git
cd cpp-drift
cmake -S games/drift-game -B games/drift-game/build -DCMAKE_BUILD_TYPE=Release
cmake --build games/drift-game/build --parallel
ctest --test-dir games/drift-game/build --output-on-failure
./setup-hub.command
open index.html
```

Click **Drift Game**. If your browser asks to open **Drift Garage Launcher**, approve the request. The game opens in its own window. The other covers launch their corresponding builds once you’ve built them. [Build the Metal games](#build-and-play)

### Run Drift Game directly

Drift Game also builds on Linux and Windows with a C++17 compiler and Raylib’s platform dependencies. Run the first four commands from the quick start above, then use the direct executable for your platform. [Drift Game build and run instructions](games/drift-game/README.md)

## Projects

| Game | Stack | What to look for |
| --- | --- | --- |
| [Drift Game](games/drift-game/README.md) | C++17 · Raylib | Yellow FD3S, three camera views, and a HUD layout tested at narrow window sizes. |
| [Tokyo / Night Shift](games/tokyo-drift/README.md) | C++26 · SDL2 · Metal | A dim concrete garage, procedural tire smoke, and a scripted resize and drift capture mode. |
| [Tokyo // Rotary](games/tokyo-drift-metal/README.md) | C++26 · SDL2 · Metal | A macOS app bundle with a procedural garage, audio synthesis, and an integration smoke run. |
| [Tokyo RX-7 Drift](games/tokyo-rx7-drift/README.md) | C++26 · SDL2 · Metal | A vector HUD with individual wheel loads, procedural garage geometry, and 240 Hz physics. |
| [RX-7 Garage](games/rx7-garage/README.md) | C++26 · SDL2 · Metal | An underground garage, bitmap HUD lettering, and a separate fixed-step simulation. |
| [Tokyo Garage Drift](games/rx7drift/README.md) | C++26 · SDL2 · Metal | Gamepad support, manual shifting, reverse-Z rendering, and a 240 Hz simulation. |

![Tokyo Night Shift gameplay showing the red RX-7 sliding beside a concrete pillar with smoke, skid marks, and a drift score](docs/media/night-shift-drift.png)

*Tokyo / Night Shift during its native scripted drift run. The game rendered this frame through Metal.*

<details>
<summary>More screenshots and a keyboard walkthrough</summary>

![Tokyo Night Shift at spawn with its controls, speedometer and drift score visible](docs/media/night-shift-start.png)

*Tokyo / Night Shift at spawn. This is a native Metal framebuffer capture.*

![Animated screen capture cycling keyboard focus through the six Drift Garage game covers](docs/media/hub-keyboard.gif)

*Keyboard walkthrough recorded from the offline hub. The six illustrated covers are launcher artwork. The two Night Shift images are gameplay captures.*

</details>

## Learn

### Game hub

The hub is a static page you open from Finder. It reads the [catalog](#game-catalog) from disk and gives each game a cover and a play link. On macOS, that link asks the registered launcher to start the game. A fresh checkout needs the [one-time launcher setup](#setup-hubcommand). [Offline launch research](docs/offline-launch-research.md)

### Standalone game builds

Each game is a separate CMake project. You can build one to play it, or build all six to fill the garage. The five Metal games target Apple Silicon macOS and require a C++26-capable toolchain. The Raylib game targets C++17 and has its own platform instructions. [Project list](#projects)

The physics tests can run without a graphics window. Each project offers a [headless build option](#drift_build_game), so you can exercise its available CTest suites independently of Metal or Raylib setup.

### Game catalog

A single catalog links what you see in the hub to what macOS launches. The browser renders the labels and cover. The native launcher resolves the matching game inside its own folder. Adding a tile takes a project folder, its executable, and one entry. [Catalog fields](#reference)

## Guides

### Build and play

For all five Metal games, use CMake 3.28 or newer, Ninja, and Apple Clang with C++26 support. Their first native builds may fetch SDL2 and Apple’s metal-cpp headers. With Homebrew installed, `brew install cmake ninja` supplies the build tools.

Run the following from the collection root to build every Metal game. The subshell lets each project resolve its own presets.

```bash
for game in tokyo-drift tokyo-drift-metal tokyo-rx7-drift rx7-garage rx7drift; do
  (
    cd "games/$game" &&
    cmake --preset release &&
    cmake --build --preset release --parallel
  ) || exit 1
done
```

Open the hub with `open index.html`, or run the built games directly from the collection root.

| Game | Release launch command |
| --- | --- |
| Drift Game | `./games/drift-game/build/tokyo_rx7_drift` |
| Tokyo / Night Shift | `./games/tokyo-drift/build/release/tokyo-drift` |
| Tokyo // Rotary | `open games/tokyo-drift-metal/build/release/tokyo_drift.app` |
| Tokyo RX-7 Drift | `./games/tokyo-rx7-drift/build/release/tokyo_rx7_drift` |
| RX-7 Garage | `./games/rx7-garage/build/release/rx7_garage` |
| Tokyo Garage Drift | `./games/rx7drift/build/release/bin/rx7drift` |

### Run the headless tests

Choose a game directory. Use a C++17 compiler for Drift Game or a C++26-capable compiler for a Metal project. The example selects RX-7 Garage and uses a separate build directory for the [headless option](#drift_build_game).

```bash
cd games/rx7-garage
cmake -S . -B build/headless -DDRIFT_BUILD_GAME=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/headless --config Release
ctest --test-dir build/headless -C Release --output-on-failure
```

The game READMEs describe which suites, sanitizer presets, and optional native smoke checks are available. [Project list](#projects)

### Add a game to the hub

1. Put the new project in `games/<id>/` and build it.
2. Add one record to [hub/games.js](hub/games.js). Use the basename of the project folder and a launch path relative to that folder. The records inside the array use JSON syntax.
3. Place a square cover in `hub/icons/` and name it in the record, or omit the cover fields to use the built-in wheel artwork.
4. Reload the hub and open the new cover. From the collection root, run `python3 scripts/check-docs.py` to check the catalog and README links. [Catalog fields](#reference)

This record is the entry for Tokyo Garage Drift.

```json
{
  "id": "rx7drift",
  "name": "Tokyo Garage Drift",
  "detail": "Metal · C++26",
  "launch": "build/release/bin/rx7drift"
}
```

### Fix a launch that fails

| What you see | What to do |
| --- | --- |
| Your browser reports that the launcher is unavailable. | Run the [one-time launcher setup](#setup-hubcommand), then reopen the local hub. This also applies after moving the project folder. |
| The launcher says the game could not be opened. | Build that game and compare the resulting file with its [launch path](#launch). |
| The page shows a cover, then asks to open another app. | Approve **Open Drift Garage Launcher** to start the native game. |
| CMake rejects the Metal compiler mode. | Use Apple Clang with `-std=c++26` or `-std=c++2c` support and configure a fresh build directory. See the game’s own prerequisites. |

## Reference

### setup-hub.command

Run `./setup-hub.command` from the collection root on a Mac with the Xcode command-line tools installed. It builds and registers the launcher in `hub/build/`. Run it once per checkout or after moving the collection. [Game hub](#game-hub)

### DRIFT_BUILD_GAME

Set `-DDRIFT_BUILD_GAME=OFF` at CMake configure time to skip the native game and build its headless targets. The Metal games default to enabling the native game on macOS. Drift Game defaults to enabling it on its supported desktop platforms. [Standalone game builds](#standalone-game-builds)

### id

The folder name under `games/` and the ID used in the game’s launch link. Use lowercase ASCII letters and digits separated by single hyphens. IDs must be unique. [Game catalog](#game-catalog)

### name

The game's title on the tile and in the launcher's error message. [Game catalog](#game-catalog)

### detail

The smaller label beneath the title, such as `Metal · C++26`. [Game catalog](#game-catalog)

### launch

The path from the game's folder to its built executable or `.app`. Use a relative path inside that folder. [Game catalog](#game-catalog)

### icon

Optional filename in `hub/icons/`. Use a square image for an individual cover. When omitted, the hub uses the built-in wheel artwork. [Game catalog](#game-catalog)

### tile

Optional zero-based position on the bundled three-column cover sheet. Use `0` through `5` in reading order with `garage-covers.webp`. Omit it for individual square images. [Game catalog](#game-catalog)

## Source Markdown

The [original source documents](games/source-markdown/) record the versions used for Drift Game, Tokyo RX-7 Drift, and RX-7 Garage. The runnable source lives in the standalone project folders. [Project list](#projects)
