// hud.hpp — screen-space HUD built from coloured quads (no textures, no font files).
#pragma once

#include <array>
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

/// One tyre's live readout for the telemetry overlay (FL, FR, RL, RR order).
struct HudWheel {
    double load_n{0};        ///< normal load, N
    double utilization{0};   ///< 0..1 share of available friction in use
    double combined_slip{0}; ///< 1 == peak grip; above it the tyre is sliding
    double slip_angle{0};    ///< rad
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
    bool show_telemetry{false};
    std::array<HudWheel, 4> wheels{};
    double diff_lock_nm{0};
    double steer_angle{0};   ///< road-wheel angle, rad (+ left)
    double yaw_rate{0};      ///< rad/s (+ left)
    double forward_speed{0}; ///< m/s along the heading (negative when reversing)
    const char* camera_name{"CHASE"};
    const char* paint_name{"VINTAGE RED"};
    const char* diff_name{"2-WAY LSD"};
    const char* engine_map_name{"STREET 325PS"};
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
