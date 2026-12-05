// hud.hpp — screen-space HUD built from coloured quads (no textures, no font files).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gfx {

/// Matches `struct HudVertex` in MSL (packed_float2 + packed_float4 = 24 bytes).
struct HudVertex {
    float x, y;
    float r, g, b, a;
};
static_assert(sizeof(HudVertex) == 24, "HudVertex layout must match the MSL struct");

struct Rgba {
    float r, g, b, a;
};

struct HudState {
    double speed_kmh{0};
    double rpm{0};
    double boost{0};  ///< 0..1 sequential twin-turbo boost
    double redline{8000};
    double rpm_max{9000};
    int gear{1};
    bool manual{false};
    double combo{0};
    double multiplier{1};
    double total{0};
    double best{0};
    double drift_angle{0};
    bool drifting{false};
    double fps{0};
    int physics_hz{240};
    bool muted{false};
    bool paused{false};
    bool show_help{true};
    bool controller{false};
    double impact_flash{0};  ///< 0..1
    double time_s{0};        ///< wall-clock seconds, drives blinking indicators
    const char* camera_name{"CHASE"};
    const char* paint_name{"VINTAGE RED"};
    const char* diff_name{"2-WAY LSD"};
};

class HudBatch {
public:
    std::vector<HudVertex> verts;

    void clear() { verts.clear(); }
    void rect(float x, float y, float w, float h, Rgba c);
    /// Draws text with the 5x7 font at integer pixel `scale`; returns width in pixels.
    float text(const std::string& s, float x, float y, float scale, Rgba c, bool shadow = true);
    static float text_width(const std::string& s, float scale);
};

/// UI scale for a drawable of w x h pixels: integer font-pixel size that keeps the HUD legible
/// on a 1x display, unchanged in physical size on Retina, and inside narrow windows.
int hud_scale(std::uint32_t w, std::uint32_t h);

void build_hud(HudBatch& batch, const HudState& s, std::uint32_t w, std::uint32_t h);

}  // namespace gfx
