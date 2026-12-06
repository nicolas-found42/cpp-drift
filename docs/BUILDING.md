# Building RX-7 Drift

Use CMake 3.25 or newer, Python 3.10 or newer for repository checks, and a compiler accepting
`-std=c++26` or `-std=c++2c`. The configure probe checks the compiler's actual language mode.
Install Ninja for the commands that select it.

## Native macOS

Metal is the default backend on arm64 macOS 13 or newer. Install Apple's command-line tools and
CMake, then configure in the repository root.

```bash
cmake --preset release
cmake --build --preset release
ctest --preset release
open build/release/bin/rx7drift.app
```

The release links SDL2 statically and emits the Finder bundle plus the `build/release/bin/rx7drift`
terminal entry point. `cmake --install build/release --prefix <destination>` installs the app.
The debug preset enables ASan and UBSan. Set `-DDRIFT_APPLE_CPU=apple-m2` at configure time
when you mean to optimize a release for that CPU.

## Linux and Windows

The portable preset builds the same game over OpenGL 3.3 core and SDL2. Linux needs a working
desktop OpenGL driver and X11 or Wayland development headers for the selected SDL platforms.
On Windows use an MSYS2 CLANG64 shell with the Clang, CMake, Ninja and Python packages installed.
Run from the repository root.

```bash
cmake --preset portable -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
cmake --build --preset portable
ctest --preset portable
```

Launch `./build/portable/bin/rx7drift` on Linux or `./build/portable/bin/rx7drift.exe` in the
CLANG64 shell. The MinGW release links the compiler runtimes statically, so the executable
can also open outside the compiler shell. On macOS the portable preset gives an OpenGL Finder bundle. Its reference
captures open a hidden SDL context, which needs a graphics-capable video driver. Metal
reference captures use an offscreen texture without a window.

## Offline and headless builds

Use `-DDRIFT_FETCH_DEPENDENCIES=OFF` with local, extracted SDL2 sources supplied as
`-DFETCHCONTENT_SOURCE_DIR_SDL2=/path/to/SDL2`. For Metal also set
`-DMETAL_CPP_DIR=/path/to/metal-cpp`. Alternatively `-DDRIFT_USE_SYSTEM_SDL2=ON` accepts an
installed SDL2 2.24 or newer that publishes `SDL2::SDL2-static`. The default fetch verifies both
archive hashes. [Dependency pins](../cmake/NativeDependencies.cmake)

Use `-DDRIFT_BUILD_GAME=OFF` to build only the headless simulation, tests, and tools without
graphics and audio dependencies. Use `-DDRIFT_BUILD_TESTS=OFF` when you want only the game and
its simulation library.

## Browser and offline site

The browser build uses the same C++ simulation, SDL input and OpenGL scene code through
WebGL 2. The [docs site](https://nicolas-found42.github.io/cpp-drift/) links to the game.
Select **Start driving** in the game page to start graphics, input and audio. To play offline,
extract the site's download and open its `index.html` in the browser. The game bundles its
WebAssembly in `play.html`, so the extracted site opens without a web server.

With Emscripten 4.0.20 active and Ninja installed, run from the repository root. Choose a
fresh output directory for the site.

```bash
emcmake cmake -S . -B build/web -G Ninja -DCMAKE_BUILD_TYPE=Release -DDRIFT_BUILD_TESTS=OFF
cmake --build build/web
python3 -m venv build/docs-env
build/docs-env/bin/python -m pip install markdown-it-py==4.3.0
build/docs-env/bin/python scripts/build-site.py --game build/web/bin/play.html --out build/site
```

The `build/site/index.html` page, rendered guides, browser game and offline ZIP come from the
same build. GitHub Actions builds these files for pull requests and deploys on pushes to
`main`. [Pages workflow](../.github/workflows/pages.yml)
