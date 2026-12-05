# Build-time dependencies

No external asset files are used. The first macOS configure can fetch two source
dependencies, each pinned to an archive and SHA256 in `cmake/Dependencies.cmake`.

| Dependency | Source | License |
| --- | --- | --- |
| SDL2 2.32.10 | https://github.com/libsdl-org/SDL/releases/tag/release-2.32.10 | zlib; see the downloaded source's LICENSE.txt |
| Apple metal-cpp_26 | https://developer.apple.com/metal/cpp/ | Apache License 2.0; see the downloaded headers and license |

SDL2 is linked statically into the game. Its macOS platform implementation uses
Apple's C/Objective-C APIs internally. Every application/library/test source in
this project is C++26 `.cpp`; there are no Objective-C++ `.mm` files.

Metal, QuartzCore, Foundation, the frameworks required by SDL2, and the C/C++
standard runtimes are provided by macOS and the selected compiler toolchain.
Debug builds also use that compiler's sanitizer runtimes. There are no downloaded
car models, recorded sounds, texture images, external fonts, or precompiled
shader libraries.
