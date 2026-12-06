// Binary P6 output shared by the native and portable renderers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace gfx {

inline bool write_bgra_ppm(const std::string& path, std::uint32_t w, std::uint32_t h,
                           const std::uint8_t* pixels, std::size_t stride, bool bottom_up,
                           std::string& error) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        error = "cannot open capture output: " + path;
        return false;
    }
    out << "P6\n" << w << ' ' << h << "\n255\n";
    std::vector<char> row(static_cast<std::size_t>(w) * 3u);
    for (std::uint32_t y = 0; y < h; ++y) {
        const auto* src = pixels + static_cast<std::size_t>(bottom_up ? h - 1 - y : y) * stride;
        for (std::size_t x = 0; x < w; ++x) {
            row[x * 3] = static_cast<char>(src[x * 4 + 2]);
            row[x * 3 + 1] = static_cast<char>(src[x * 4 + 1]);
            row[x * 3 + 2] = static_cast<char>(src[x * 4]);
        }
        out.write(row.data(), static_cast<std::streamsize>(row.size()));
    }
    out.close();
    if (!out) {
        error = "failed writing capture output: " + path;
        return false;
    }
    return true;
}

}  // namespace gfx
