# Tokyo RX-7 Drift

A Mazda RX-7 drifting game in a procedural Tokyo garage, extracted from [game-code-2.md](../source-markdown/game-code-2.md). It uses SDL2 for the window, input, and audio and Metal for rendering.

## Build and play

Use an Apple Silicon Mac, CMake 3.26 or newer, and Apple Clang with C++26 support. The first native configuration downloads pinned SDL2 source and Apple's metal-cpp headers. SDL2 links statically.

```sh
cmake --preset release
cmake --build --preset release --parallel
./build/release/tokyo_rx7_drift
```

## Test

The debug preset enables AddressSanitizer and UndefinedBehaviorSanitizer.

```sh
cmake --preset debug
cmake --build --preset debug --parallel
ctest --preset debug
```

For a build that skips SDL2 and Metal, use the [collection's headless instructions](../../README.md#run-the-headless-tests).

## Controls

| Input | Action |
| --- | --- |
| W / Up, S / Down | Throttle, brake or reverse |
| A / D or Left / Right | Steer |
| Space | Handbrake |
| R | Reset |
| M | Mute or unmute |
| Esc | Quit |

## Source layout

- [src/app/](src/app/) contains the SDL loop, Metal renderer and shaders, procedural meshes, HUD, and audio.
- [include/physics/](include/physics/) and [src/physics/](src/physics/) contain the garage map, vehicle dynamics, and collision library.
- [tests/](tests/) covers weight transfer, tire slip, and collisions.
