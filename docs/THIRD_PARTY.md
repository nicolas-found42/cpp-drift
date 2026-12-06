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
