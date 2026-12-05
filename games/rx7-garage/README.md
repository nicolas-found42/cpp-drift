# RX-7 Garage

A Mazda RX-7 drifting game in a procedural underground garage, extracted from [game-code-3.md](../source-markdown/game-code-3.md). It uses Metal rendering, SDL2 input and audio, and a 240 Hz fixed-step simulation.

## Build and play

Use an Apple Silicon Mac, CMake 3.26 or newer, and Apple Clang with C++26 support. The first native configuration downloads pinned SDL2 source and Apple's metal-cpp headers. SDL2 links statically.

```sh
cmake --preset release
cmake --build --preset release --parallel
./build/release/rx7_garage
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
| C | Cycle camera |
| R | Reset |
| M | Mute or unmute |
| Esc | Quit |

## Source layout

- [src/game/](src/game/) contains the SDL loop, Metal renderer and shaders, procedural meshes, HUD font, and audio.
- [src/sim/](src/sim/) contains vehicle dynamics, garage layout, and collisions.
- [tests/](tests/) covers weight transfer, tire grip, and collisions.
