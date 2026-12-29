# Third-party components

The build pins the upstream archives and SHA-256 hashes in one place. The Apple renderer uses
Apple's metal-cpp headers from the macOS 15.2 archive under the accompanying Apple license. SDL
2.32.10 handles windows, controllers and audio and uses the zlib license. By default the build
links SDL statically. The OpenGL backend uses the system graphics driver through SDL's context
and function loading. [Dependency declarations](../cmake/NativeDependencies.cmake),
[Apple metal-cpp](https://developer.apple.com/metal/cpp/),
[SDL 2.32.10 license](https://github.com/libsdl-org/SDL/blob/release-2.32.10/LICENSE.txt)

The baked FD3S wireframe retains the source attribution recorded before consolidation. The game
generates the environment, wheels, shading, HUD and audio from its C++ sources. [Model reference catalogue](rx7-fd3s-reference-images.md)

The HUD signed-distance-field atlas is generated from OFL-1.1 fonts distributed by
[`storytold/craft-fonts`](https://github.com/storytold/craft-fonts): Noto Sans Condensed SemiBold
(`game/assets/fonts/noto-sans-condensed-OFL.txt`), Liberation Mono Regular
(`game/assets/fonts/liberation-mono-OFL.txt`), and a 72-glyph subset of Shippori Mincho Regular
renamed `shippori-mincho-RX7HudSubset.ttf` (`game/assets/fonts/shippori-mincho-OFL.txt`). The
licence texts travel beside the font files. The pictogram sheet and graphite tile in `docs/ui/`
were authored with the Storytold open-source craft tools; design artefacts in `docs/ui/` are
first-party work released under the repository's licence.
