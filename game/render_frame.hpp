// Frame data shared by the Metal and OpenGL backends.
#pragma once

#include <array>
#include <vector>

#include "hud.hpp"
#include "mathx.hpp"
#include "meshgen.hpp"

namespace gfx {

inline constexpr int kMaxLights = 20;

/// Matches `struct FrameUniforms` in MSL (816 bytes).
struct alignas(16) FrameUniforms {
    float view_proj[16];
    float camera_pos[4];
    float fog[4];
    float head_pos[4];
    float head_dir[4];
    float params[4];
    float extra[4];
    float paint_color[4];
    float lights[kMaxLights][4];
    float light_colors[kMaxLights][4];  ///< linear rgb tint per light, w unused
};
static_assert(sizeof(FrameUniforms) == 816, "FrameUniforms must match MSL");

/// Everything the renderer needs for one frame. Pointers are borrowed for the call only.
struct RenderFrame {
    FrameUniforms frame{};
    M4 car_body{};                        ///< body transform (includes pitch/roll)
    M4 car_ground{};                      ///< ground-plane transform (shadow)
    std::array<M4, 4> wheels{};           ///< per-wheel transforms (steer + spin)
    std::array<M4, 4> calipers{};         ///< non-spinning brake caliper transforms (steer only)
    std::array<M4, 2> headlight_pods{};   ///< articulated left/right pop-up headlight pods
    const std::vector<Vertex>* props{nullptr};  ///< dynamic opaque world geometry (pickups & gates)
    const std::vector<Vertex>* skids{nullptr};
    std::uint64_t skid_epoch{0};
    std::uint64_t skid_writes{0};
    const std::vector<Vertex>* smoke{nullptr};
    const std::vector<Vertex>* flames{nullptr};
    const HudBatch* hud{nullptr};
    float clear_rgb[3]{0.014f, 0.018f, 0.024f};
};

}  // namespace gfx
