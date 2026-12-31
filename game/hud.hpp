// hud.hpp — screen-space HUD built from SDF glyph/icon quads and a small material tile.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "hud_atlas.hpp"

namespace gfx {

/// Matches `struct HudVertex` in MSL (packed_float2 + packed_float4 + packed_float2 + float).
struct HudVertex {
    float x, y;
    float r, g, b, a;
    float u, v;
    float mode;  ///< 0 = SDF atlas coverage, 1 = material tile
};
static_assert(sizeof(HudVertex) == 36, "HudVertex layout must match the MSL struct");

struct Rgba {
    float r, g, b, a;
    bool operator==(const Rgba&) const = default;
};

/// One tyre's live readout for the telemetry overlay (FL, FR, RL, RR order).
struct HudWheel {
    double load_n{0};        ///< normal load, N
    double utilization{0};   ///< 0..1 share of available friction in use
    double combined_slip{0}; ///< 1 == peak grip; above it the tyre is sliding
    double slip_angle{0};    ///< rad
};

enum class HudButton { Mute = 0, Reset, Pause, Camera, NextFloor, Controls, Telemetry, None };

enum class RunEnd { None, Crash, Finish, NoRoute };

struct HudState {
    RunEnd run_end{RunEnd::None};
    bool planning{false};
    HudButton hovered{HudButton::None};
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
    double slip_deg{0};      ///< signed body slip, deg (+ = velocity left of the nose, tail out left)
    bool drifting{false};
    bool near_pillar{false}; ///< "PILLAR CLIP" bonus running
    bool scraping{false};    ///< touching something: the slide earns nothing
    bool circling{false};    ///< going in circles / donutting: penalized
    bool zigzagging{false};  ///< straight-line fish-tailing ("manji"): penalized
    int links{0};            ///< drifts chained into the running combo
    int floor_changes{0};    ///< floors climbed/descended during the running combo
    int pickups_collected{0}; ///< pickups collected on the active floor
    int pickups_total{0};     ///< total pickups on the active floor (0 hides indicator)
    int floors_cleared{0};    ///< floors cleared & banked through unlocked ramp gates
    bool gate_open{false};    ///< true when all pickups on the current floor are collected
    double pickup_pts{0};     ///< points added by most recent pickup
    double pickup_age{1e9};   ///< seconds since last pickup
    double gate_banked{0};    ///< points banked at most recent unlocked ramp gate
    double gate_banked_age{1e9};
    double early_ramp_age{1e9};
    double banked{0};        ///< points of the last combo that banked
    double banked_age{1e9};  ///< seconds since it banked
    double fps{0};
    int physics_hz{240};
    bool muted{false};
    bool audio_available{true};  ///< false: no audio device (shown as AUDIO OFF, not MUTED)
    bool assist{false};          ///< arcade stability assist on
    bool handbrake{false};
    bool paused{false};
    bool show_help{false};
    bool controller{false};
    double impact_flash{0};  ///< 0..1
    double time_s{0};        ///< wall-clock seconds, drives blinking indicators
    bool show_telemetry{false};
    std::array<HudWheel, 4> wheels{};
    double diff_lock_nm{0};
    double steer_angle{0};   ///< road-wheel angle, rad (+ left)
    double yaw_rate{0};      ///< rad/s (+ left)
    double forward_speed{0}; ///< m/s along the heading (negative when reversing)
    double accel_long_g{0};  ///< body-frame acceleration in g (+ forward)
    double accel_lat_g{0};   ///< (+ left)
    double load_ref_n{3500}; ///< static per-wheel load: pads read green here, red at 1.7x
    const char* camera_name{"CHASE"};
    const char* level_name{"B2 GARAGE"};
    const char* floor_code{nullptr};  ///< optional short floor badge ("B2F".."RF")
    bool on_ramp{false};
    const char* paint_name{"VINTAGE RED"};
    const char* diff_name{"2-WAY LSD"};
    const char* engine_map_name{"STREET 325PS"};
};

struct HudRect {
    float x{0}, y{0}, w{0}, h{0};
    bool visible() const { return w > 0.0f && h > 0.0f; }
    bool contains(float px, float py) const {
        return visible() && px >= x && px < x + w && py >= y && py < y + h;
    }
    bool overlaps(const HudRect& o) const {
        return visible() && o.visible() && x < o.x + o.w && o.x < x + w && y < o.y + o.h &&
               o.y < y + h;
    }
};

/// Where every HUD element sits for a given state and drawable size. build_hud draws into
/// exactly these rects; tests check them for bounds and overlaps, main hit-tests clicks.
struct HudLayout {
    float u{1};  ///< HUD logical pixel size
    float m{8};  ///< outer margin
    HudRect score, telemetry, status, tach, help, banner, pause;
    HudRect chassis;  ///< load and G indicators inside the instrument cluster
    HudRect slip;  ///< signed slip gauge inside the score plate
    std::array<HudRect, 4> buttons{};  ///< Mute through Camera, in display order
    std::string banner_title, banner_line;
    Rgba banner_colour{1, 1, 1, 1};
    float banner_scale{1};      ///< title em size in drawable pixels
    float banner_line_scale{1}; ///< detail em size in drawable pixels
    bool status_compact{false}; ///< combined course and camera on short windows
    /// Every element that must not overlap another (the pause panel is a modal overlay).
    std::vector<HudRect> panels() const;
};

class HudBatch {
public:
    std::vector<HudVertex> verts;

    void clear();
    /// Redraws over the previous frame's vertices. A text line drawn again with the same arguments
    /// at the same place in the batch is already there and is left untouched.
    void begin_frame();
    /// Drops whatever the previous frame drew past the end of this one.
    void end_frame();
    void quad(float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3, Rgba c);
    void quad_uv(float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3,
                 float u0, float v0, float u1, float v1, Rgba c, float mode);
    void triangle(float x0, float y0, float x1, float y1, float x2, float y2, Rgba c);
    void triangle_uv(float x0, float y0, float x1, float y1, float x2, float y2,
                     float u0, float v0, float u1, float v1, float u2, float v2, Rgba c, float mode);
    void rect(float x, float y, float w, float h, Rgba c);
    void rect_material(float x, float y, float w, float h, Rgba c, float tile_px);
    void line(float x0, float y0, float x1, float y1, float thickness, Rgba c);
    /// Draws text with SDF glyphs; `px` is the em height in drawable pixels and `y` is the em-box
    /// top. Returns the drawn width in pixels.
    float text(std::string_view s, float x, float y, float px, Rgba c, bool shadow = true,
               float tracking = 0.0f,
               hud_atlas::Face face = hud_atlas::Face::Display);
    float icon(hud_atlas::Icon id, float x, float y, float px, Rgba c);
    static float text_width(std::string_view s, float px, float tracking = 0.0f,
                            hud_atlas::Face face = hud_atlas::Face::Display);

    /// Partition of `verts` for GPU-retained static HUD upload:
    ///   [0, pre_vertex_count())                           — pre-panel flash overlay (0 or 6 verts)
    ///   [pre_vertex_count(), pre + static_vertex_count()) — static panels/labels (cached on GPU)
    ///   [pre + static_vertex_count(), verts.size())       — dynamic per-frame widgets
    std::size_t pre_vertex_count() const noexcept { return pre_count_; }
    std::size_t static_vertex_count() const noexcept { return static_end_ - pre_count_; }
    std::size_t dynamic_vertex_count() const noexcept { return verts.size() - static_end_; }
    std::uint64_t static_revision() const noexcept { return static_revision_; }

private:
    friend const HudLayout& build_hud_cached(HudBatch& batch, const HudState& s,
                                             std::uint32_t w, std::uint32_t h);

    struct Line {
        static constexpr std::size_t kInlineCap = 128;
        std::array<char, kInlineCap> inline_buf{};
        std::string overflow;
        std::size_t len{0};
        float x{0}, y{0}, px{0}, tracking{0};
        Rgba colour{0, 0, 0, 0};
        bool shadow{false};
        std::uint8_t face{0};
        std::size_t begin{0}, end{0};  ///< vertex range in `verts`
        float width{0};

        bool equals(std::string_view s) const noexcept;
        void assign(std::string_view s);
    };

    struct StaticKey {
        bool valid{false};
        std::uint32_t w{0}, h{0};
        bool has_pre{false};
        bool show_help{false};
        bool show_telemetry{false};
        bool paused{false};
        bool muted{false};
        bool audio_available{true};
        bool assist{false};
        bool controller{false};
        bool manual{false};
        bool handbrake{false};
        double redline{0};
        double rpm_max{0};
        HudButton hovered{HudButton::None};
        std::string camera_name;
        std::string level_name;
        std::string floor_code;
        bool on_ramp{false};
        int pickups_collected{0};
        int pickups_total{0};
        bool gate_open{false};
        std::string paint_name;
        std::string diff_name;
        std::string engine_map_name;
    };

    HudVertex* append(std::size_t count);
    float glyphs(std::string_view s, float x, float y, float px, Rgba c,
                 float tracking, hud_atlas::Face face, bool shadow);

    std::vector<Line> lines_;
    std::size_t vertex_{0};  ///< where the next vertex goes
    std::size_t line_{0};    ///< which text line of the frame comes next

    StaticKey static_key_{};
    HudLayout cached_layout_{};
    std::size_t pre_count_{0};
    std::size_t static_end_{0};
    std::size_t static_line_end_{0};
    std::size_t last_frame_verts_{0};
    std::uint64_t static_revision_{0};
};

/// UI scale for a drawable of w x h pixels: logical pixel size that keeps the HUD legible
/// on a 1x display, unchanged in physical size on Retina, and inside narrow windows.
float hud_scale(std::uint32_t w, std::uint32_t h);

HudLayout hud_layout(const HudState& s, std::uint32_t w, std::uint32_t h);

/// Builds the HUD and returns a reference to the batch's cached layout (zero per-frame heap copy).
const HudLayout& build_hud_cached(HudBatch& batch, const HudState& s, std::uint32_t w,
                                  std::uint32_t h);

/// Builds the HUD and returns the layout it used.
HudLayout build_hud(HudBatch& batch, const HudState& s, std::uint32_t w, std::uint32_t h);

/// The button under a drawable-pixel position, or HudButton::None.
HudButton hud_hit(const HudLayout& layout, float x, float y);

/// The best combo of the session: survives a reset and counts a running combo live.
double session_best(double previous, double best_combo, double running_combo);

}  // namespace gfx
