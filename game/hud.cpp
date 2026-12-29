#include "hud.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string_view>

namespace gfx {

namespace {

// ---------------------------------------------------------------------------------------------
// Palette — Tokyo bayside instrument shop, late 1990s: warm bone ink, signal vermilion,
// anodized graphite plates and a single cold teal for clean telemetry.
// ---------------------------------------------------------------------------------------------
constexpr Rgba kWhite{0.95f, 0.93f, 0.89f, 1.0f};
constexpr Rgba kInk{0.035f, 0.043f, 0.039f, 1.0f};
constexpr Rgba kAccent{1.0f, 0.36f, 0.14f, 1.0f};
constexpr Rgba kSand{0.93f, 0.76f, 0.48f, 0.95f};
// Semantically shared warning colours (the HUD tests pin these exact values).
constexpr Rgba kAmber{1.0f, 0.70f, 0.12f, 1.0f};
constexpr Rgba kRed{1.0f, 0.18f, 0.12f, 1.0f};
constexpr Rgba kCyan{0.42f, 0.80f, 0.73f, 1.0f};
constexpr Rgba kGreen{0.42f, 0.86f, 0.46f, 1.0f};
constexpr Rgba kDim{0.56f, 0.58f, 0.54f, 1.0f};
constexpr Rgba kFaint{0.56f, 0.58f, 0.54f, 0.58f};
constexpr Rgba kPlate{0.026f, 0.033f, 0.030f, 0.86f};
constexpr Rgba kPlateSoft{0.030f, 0.038f, 0.035f, 0.70f};
constexpr Rgba kTrack{0.95f, 0.93f, 0.89f, 0.14f};
constexpr Rgba kHair{0.95f, 0.93f, 0.89f, 0.20f};
constexpr Rgba kAccentSoft{1.0f, 0.36f, 0.14f, 0.30f};

constexpr float kPi = 3.14159265358979323846f;

std::atomic<std::uint64_t> g_next_hud_revision{1};
std::uint64_t next_hud_revision() noexcept {
    return g_next_hud_revision.fetch_add(1, std::memory_order_relaxed);
}

constexpr std::string_view safe_sv(const char* p) noexcept {
    return p != nullptr ? std::string_view(p) : std::string_view{};
}

char* append_ull(char* p, unsigned long long n) noexcept {
    char tmp[24];
    int k = 0;
    do {
        tmp[k++] = static_cast<char>('0' + (n % 10ULL));
        n /= 10ULL;
    } while (n != 0ULL);
    while (k > 0) *p++ = tmp[--k];
    return p;
}

char* append_with_commas(char* p, double v) noexcept {
    const double clamped = std::isfinite(v) ? std::max(0.0, v) : 0.0;
    unsigned long long n = static_cast<unsigned long long>(std::llround(clamped));
    char tmp[32];
    int k = 0;
    int digits = 0;
    do {
        if (digits > 0 && digits % 3 == 0) tmp[k++] = ',';
        tmp[k++] = static_cast<char>('0' + (n % 10ULL));
        n /= 10ULL;
        ++digits;
    } while (n != 0ULL);
    while (k > 0) *p++ = tmp[--k];
    return p;
}

char* append_fixed0(char* p, std::size_t cap, double v) noexcept {
    if (std::isfinite(v) && v >= 0.0 && v < 1e15) {
        const auto n = static_cast<unsigned long long>(std::rint(v));
        return append_ull(p, n);
    }
    const int n = std::snprintf(p, cap, "%.0f", v);
    return n > 0 ? p + std::min<std::size_t>(static_cast<std::size_t>(n), cap - 1) : p;
}

char* append_fixed1(char* p, std::size_t cap, double v) noexcept {
    if (std::isfinite(v) && v >= 0.0 && v < 1e14) {
        const auto tenths = static_cast<unsigned long long>(std::rint(v * 10.0));
        p = append_ull(p, tenths / 10ULL);
        *p++ = '.';
        *p++ = static_cast<char>('0' + (tenths % 10ULL));
        return p;
    }
    const int n = std::snprintf(p, cap, "%.1f", v);
    return n > 0 ? p + std::min<std::size_t>(static_cast<std::size_t>(n), cap - 1) : p;
}

char* append_sv(char* p, std::string_view sv) noexcept {
    if (!sv.empty()) {
        std::memcpy(p, sv.data(), sv.size());
        p += sv.size();
    }
    return p;
}

std::string_view format_fps_line(char (&buf)[64], double fps, int physics_hz) noexcept {
    if (std::isfinite(fps) && fps >= 0.0 && fps < 1e9 && physics_hz >= 0) {
        const auto f = static_cast<unsigned long long>(std::rint(fps));
        char num[24];
        char* ne = append_ull(num, f);
        const std::size_t nlen = static_cast<std::size_t>(ne - num);
        char* p = buf;
        for (std::size_t pad = nlen; pad < 3; ++pad) *p++ = ' ';
        std::memcpy(p, num, nlen);
        p += nlen;
        p = append_sv(p, " FPS  PHYS ");
        p = append_ull(p, static_cast<unsigned long long>(physics_hz));
        p = append_sv(p, "HZ");
        return {buf, static_cast<std::size_t>(p - buf)};
    }
    const int n = std::snprintf(buf, sizeof buf, "%3.0f FPS  PHYS %dHZ", fps, physics_hz);
    return {buf, n > 0 ? std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(buf) - 1) : 0u};
}

std::string_view japanese_course(std::string_view level) noexcept {
    if (level == "B2 GARAGE") return "第二地下駐車場";
    if (level == "B2 PRACTICE") return "地下練習コース";
    if (level == "GYMKHANA") return "ジムカーナ";
    if (level == "FIGURE EIGHT") return "八の字";
    if (level == "P2 NIGHT SHIFT") return "ナイトシフト";
    if (level == "P3 SLALOM") return "スラローム";
    if (level == "ROOF DECK") return "屋上デッキ";
    return {};
}

struct StatusLine {
    std::string text;
    Rgba colour;
};

constexpr float kStatusPxMul = 6.2f;
constexpr float kStatusTrackMul = 0.45f;
constexpr float kStatusStepMul = 9.2f;
constexpr float kFpsPxMul = 5.2f;

std::vector<StatusLine> static_status_lines(const HudState& s, bool compact) {
    std::vector<StatusLine> out;
    out.reserve(8);
    const std::string_view cam = safe_sv(s.camera_name);
    const std::string_view lvl_raw = safe_sv(s.level_name);
    const std::string_view fcode = safe_sv(s.floor_code);
    std::string lvl_owned;
    if (!lvl_raw.empty()) {
        if (!fcode.empty()) {
            lvl_owned.append(fcode).append(" ").append(lvl_raw);
        } else {
            lvl_owned.assign(lvl_raw);
        }
    }
    const std::string_view lvl = lvl_owned;
    if (compact && !lvl.empty()) {
        std::string line;
        line.reserve(4 + cam.size() + 2 + lvl.size());
        line.append("CAM ").append(cam).append("  ").append(lvl);
        out.push_back({std::move(line), kDim});
    } else {
        std::string line;
        line.reserve(4 + cam.size());
        line.append("CAM ").append(cam);
        out.push_back({std::move(line), kDim});
    }
    if (!lvl.empty() && !compact) out.push_back({std::string(lvl), kWhite});
    if (s.on_ramp && !compact) out.push_back({"ON RAMP", kCyan});
    for (const char* name : {s.paint_name, s.diff_name, s.engine_map_name}) {
        if (name != nullptr && name[0] != '\0') out.push_back({name, kDim});
    }
    if (s.assist) out.push_back({"ASSIST ON (X)", kCyan});
    if (!s.audio_available) {
        out.push_back({"AUDIO OFF", kRed});
    } else if (s.muted) {
        out.push_back({"MUTED (M)", kRed});
    }
    if (s.controller) out.push_back({"PAD", kCyan});
    return out;
}

const char* button_label(HudButton b, const HudState& s) {
    switch (b) {
        case HudButton::Mute: return s.muted ? "UNMUTE" : "MUTE";
        case HudButton::Reset: return "RESET";
        case HudButton::Pause: return s.paused ? "RESUME" : "PAUSE";
        case HudButton::Camera: return "CAMERA";
        default: return "";
    }
}

hud_atlas::Icon button_icon(HudButton b, const HudState& s) {
    switch (b) {
        case HudButton::Mute: return s.muted ? hud_atlas::Icon::Mute : hud_atlas::Icon::Volume;
        case HudButton::Pause: return s.paused ? hud_atlas::Icon::Play : hud_atlas::Icon::Pause;
        case HudButton::Reset: return hud_atlas::Icon::Reset;
        case HudButton::Camera: return hud_atlas::Icon::Camera;
        default: return hud_atlas::Icon::Rotor;
    }
}

Rgba lerp(Rgba a, Rgba b, float t) {
    return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t,
            a.a + (b.a - a.a) * t};
}

/// Green at the static load, amber at 1.35x, red from 1.7x; unloaded tyres fade to dim.
Rgba load_colour(double load_n, double ref_n) {
    const double n = ref_n > 0.0 ? std::max(load_n, 0.0) / ref_n : 0.0;
    if (n < 1.0) return lerp(kDim, kGreen, static_cast<float>(std::clamp(n, 0.0, 1.0)));
    const float t = static_cast<float>(std::clamp((n - 1.0) / 0.7, 0.0, 1.0));
    return t < 0.5f ? lerp(kGreen, kAmber, 2.0f * t) : lerp(kAmber, kRed, 2.0f * t - 1.0f);
}

/// UTF-8 decoder for the tiny handful of Japanese glyphs baked into the serif face.
std::uint32_t next_codepoint(std::string_view s, std::size_t& i) noexcept {
    const auto b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80u) {
        ++i;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        i += 2;
        return (static_cast<std::uint32_t>(b0 & 0x1Fu) << 6) | static_cast<std::uint32_t>(b1 & 0x3Fu);
    }
    if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        const auto b2 = static_cast<unsigned char>(s[i + 2]);
        i += 3;
        return (static_cast<std::uint32_t>(b0 & 0x0Fu) << 12) |
               (static_cast<std::uint32_t>(b1 & 0x3Fu) << 6) | static_cast<std::uint32_t>(b2 & 0x3Fu);
    }
    if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        const auto b2 = static_cast<unsigned char>(s[i + 2]);
        const auto b3 = static_cast<unsigned char>(s[i + 3]);
        i += 4;
        return (static_cast<std::uint32_t>(b0 & 0x07u) << 18) |
               (static_cast<std::uint32_t>(b1 & 0x3Fu) << 12) |
               (static_cast<std::uint32_t>(b2 & 0x3Fu) << 6) | static_cast<std::uint32_t>(b3 & 0x3Fu);
    }
    ++i;
    return b0;
}

const hud_atlas::Glyph* lookup_glyph(hud_atlas::Face face, std::uint32_t cp) noexcept {
    if (const hud_atlas::Glyph* g = hud_atlas::find(face, cp); g != nullptr) return g;
    if (face != hud_atlas::Face::Display) {
        if (const hud_atlas::Glyph* g = hud_atlas::find(hud_atlas::Face::Display, cp); g != nullptr) {
            return g;
        }
    }
    return nullptr;
}

float text_width_impl(std::string_view s, float px, float tracking, hud_atlas::Face face) noexcept {
    if (px <= 0.0f || s.empty()) return 0.0f;
    float w = 0.0f;
    std::size_t count = 0;
    std::size_t i = 0;
    while (i < s.size()) {
        const std::uint32_t cp = next_codepoint(s, i);
        const hud_atlas::Glyph* g = lookup_glyph(face, cp);
        w += (g != nullptr ? g->advance : 0.50f) * px;
        ++count;
    }
    if (count > 1) w += tracking * static_cast<float>(count - 1);
    return w;
}

// ---------------------------------------------------------------------------------------------
// Layout geometry
// ---------------------------------------------------------------------------------------------
struct TachGeom {
    float cx, cy, R, left_w;
};

TachGeom tach_geom(const HudLayout& L) {
    const float lw = std::floor(0.43f * L.tach.w);
    const float rw = L.tach.w - lw;
    const float R = std::min(rw * 0.40f, L.tach.h * 0.40f);
    return {L.tach.x + lw + 0.5f * rw, L.tach.y + 0.47f * L.tach.h, R, lw};
}

struct TelemetryGeom {
    float x0, x1, load_x, bar_x, bar_w, slip_x, rows_y, footer_y;
};

TelemetryGeom telemetry_geom(const HudLayout& L) {
    const float u = L.u;
    const float x0 = L.telemetry.x + 5.0f * u;
    const float x1 = L.telemetry.x + L.telemetry.w - 5.0f * u;
    const float load_x = x0 + 13.0f * u;
    const float bar_x = x0 + 32.0f * u;
    const float bar_w = std::min(70.0f * u, std::max(10.0f * u, x1 - bar_x - 20.0f * u));
    return {x0, x1, load_x, bar_x, bar_w, x1, L.telemetry.y + 25.5f * u,
            L.telemetry.y + L.telemetry.h - 20.5f * u};
}

void compute_static_layout(HudLayout& L, const HudState& s, std::uint32_t w, std::uint32_t h) {
    L = HudLayout{};
    if (w == 0 || h == 0) return;
    const float W = static_cast<float>(w);
    const float H = static_cast<float>(h);
    const float u = static_cast<float>(hud_scale(w, h));
    const float m = 8.0f * u;
    L.u = u;
    L.m = m;

    // ---- left column: identity header, score plate, slim utility row, telemetry ---------------
    const float pw = std::clamp(0.255f * W, 100.0f * u, 172.0f * u);
    const float score_y = m + 25.0f * u;
    const float score_h = 78.0f * u;
    L.score = {m, score_y, pw, score_h};
    const float pad = 6.0f * u;
    L.slip = {m + pad, score_y + 48.0f * u, pw - 2.0f * pad, 2.5f * u};

    const float bgap = 1.75f * u;
    const float btn_w = (pw - 3.0f * bgap) / 4.0f;
    const float btn_y = score_y + score_h + 4.0f * u;
    const float btn_h = 15.0f * u;
    for (std::size_t i = 0; i < L.buttons.size(); ++i) {
        L.buttons[i] = {m + static_cast<float>(i) * (btn_w + bgap), btn_y, btn_w, btn_h};
    }
    const float buttons_bottom = btn_y + btn_h;

    // ---- bottom-right instrument cluster -------------------------------------------------------
    const float tach_w = std::clamp(0.27f * W, 124.0f * u, 176.0f * u);
    const float tach_h = std::clamp(tach_w * 0.54f, 70.0f * u, 98.0f * u);
    L.tach = {W - m - tach_w, H - m - tach_h, tach_w, tach_h};

    // ---- top-right session metadata ------------------------------------------------------------
    char fps_buf[64];
    const std::string_view fps_sv = format_fps_line(fps_buf, s.fps, s.physics_hz);
    const float fps_w = text_width_impl(fps_sv, kFpsPxMul * u, 0.0f, hud_atlas::Face::Mono);
    const float stat_px = kStatusPxMul * u;
    const float stat_track = kStatusTrackMul * u;
    const float stat_step = kStatusStepMul * u;
    for (const bool compact : {false, true}) {
        const std::vector<StatusLine> lines = static_status_lines(s, compact);
        float sw = fps_w;
        for (const StatusLine& l : lines) {
            sw = std::max(sw, text_width_impl(l.text, stat_px, stat_track, hud_atlas::Face::Display));
        }
        const std::size_t total_lines = lines.size() + 1;
        const float sh = static_cast<float>(total_lines) * stat_step + 4.0f * u;
        L.status = {W - m - sw - 2.0f * u, m - 2.0f * u, sw + 4.0f * u, sh};
        L.status_compact = compact;
        const bool tight = W < 440.0f * u;
        if (!tight && !L.status.overlaps(L.tach)) break;
    }

    // ---- chassis/G strip above the cluster ------------------------------------------------------
    float left_right = L.score.x + L.score.w;
    if (s.show_telemetry) {
        L.telemetry = {m, buttons_bottom + 4.0f * u, pw, 92.0f * u};
        left_right = std::max(left_right, L.telemetry.x + L.telemetry.w);
    }
    const float chassis_h = 34.0f * u;
    const HudRect chassis{L.tach.x, L.tach.y - 4.0f * u - chassis_h, L.tach.w, chassis_h};
    if (!chassis.overlaps(L.status) && chassis.y >= m && chassis.x >= left_right + 4.0f * u) {
        L.chassis = chassis;
    }
    const float right_left = L.chassis.visible() ? std::min(L.tach.x, L.chassis.x) : L.tach.x;

    // ---- controls card (bottom-left) ------------------------------------------------------------
    if (s.show_help) {
        const float help_w = std::min(238.0f * u, std::max(40.0f * u, right_left - 4.0f * u - m));
        const float help_h = 54.0f * u;
        const HudRect help{m, H - m - help_h, help_w, help_h};
        const float left_bottom = s.show_telemetry ? L.telemetry.y + L.telemetry.h : buttons_bottom;
        bool clear = help.y > left_bottom + 6.0f * u;
        for (const HudRect& r : {L.status, L.chassis, L.tach, L.telemetry}) {
            clear = clear && !help.overlaps(r);
        }
        if (clear) {
            L.help = help;
            L.help_lines = {
                "CONTROLS / 操作",
                "W/S  THROTTLE / BRAKE",
                "A/D  STEER",
                "Q/E  SHIFT",
                "R RESET  C CAMERA  V DIFF  B MAP  G TELEMETRY  H HIDE  P PAUSE",
            };
        }
    }

    // ---- pause card -----------------------------------------------------------------------------
    if (s.paused) {
        const float pause_w = std::min(W - 2.0f * m, 340.0f * u);
        const float pause_h = std::min(H - 2.0f * m, 156.0f * u);
        L.pause = {std::floor(0.5f * (W - pause_w)), std::floor(0.5f * (H - pause_h)), pause_w, pause_h};
    }

    // Keep telemetry visible only if it is entirely on screen and clear of the fixed panels.
    if (L.telemetry.visible()) {
        bool ok = L.telemetry.y + L.telemetry.h <= H - m + 0.5f && L.telemetry.x >= 0.0f;
        for (const HudRect& r : {L.score, L.status, L.chassis, L.tach}) {
            ok = ok && !L.telemetry.overlaps(r);
        }
        if (!ok) L.telemetry = HudRect{};
    }
    (void)telemetry_geom;
}

void update_banner_layout(HudLayout& L, const HudState& s, std::uint32_t w, std::uint32_t h) {
    L.banner = HudRect{};
    L.banner_scale = 1.0f;
    L.banner_line_scale = 1.0f;
    if (w == 0 || h == 0 || s.paused) {
        L.banner_title.clear();
        L.banner_line.clear();
        return;
    }

    char title_buf[64];
    char line_buf[96];
    std::string_view title_sv{};
    std::string_view line_sv{};
    Rgba colour = kWhite;

    if (s.impact_flash > 0.5) {
        title_sv = "CRASH!";
        colour = kRed;
    } else if (s.drifting) {
        title_sv = s.zigzagging
                       ? "ZIG-ZAG!"
                       : (s.circling ? "CIRCLING!"
                                     : (s.near_pillar ? "PILLAR CLIP!"
                                                      : (s.scraping ? "SCRAPING" : "DRIFT!")));
        colour = (s.zigzagging || s.circling)
                     ? kRed
                     : (s.near_pillar ? kCyan : (s.scraping ? kRed : kAmber));
    } else if (s.combo > 0.0) {
        title_sv = "LINK IT";
        colour = kDim;
    } else if (s.banked > 0.0 && s.banked_age < 1.6) {
        char* p = title_buf;
        *p++ = '+';
        p = append_with_commas(p, s.banked);
        title_sv = {title_buf, static_cast<std::size_t>(p - title_buf)};
        colour = kAccent;
        line_sv = "BANKED";
    }
    if (s.impact_flash <= 0.5 && s.combo > 0.0) {
        char* p = line_buf;
        *p++ = '+';
        p = append_with_commas(p, s.combo);
        p = append_sv(p, " X");
        p = append_fixed1(p, static_cast<std::size_t>(line_buf + sizeof(line_buf) - p), s.multiplier);
        if (s.links > 0) {
            p = append_sv(p, "  ");
            p = append_ull(p, static_cast<unsigned long long>(s.links));
            p = append_sv(p, " LINKED");
        }
        if (s.floor_changes > 0) {
            p = append_sv(p, " +");
            p = append_ull(p, static_cast<unsigned long long>(s.floor_changes));
            p = append_sv(p, "F");
        }
        line_sv = {line_buf, static_cast<std::size_t>(p - line_buf)};
    }

    if (title_sv.empty()) {
        L.banner_title.clear();
        L.banner_line.clear();
        return;
    }

    L.banner_colour = colour;
    if (L.banner_title != title_sv) L.banner_title.assign(title_sv.data(), title_sv.size());
    if (L.banner_line != line_sv) L.banner_line.assign(line_sv.data(), line_sv.size());

    const float W = static_cast<float>(w);
    const float H = static_cast<float>(h);
    const float u = L.u;
    const float m = L.m;
    float left_right = L.score.x + L.score.w;
    if (L.telemetry.visible()) left_right = std::max(left_right, L.telemetry.x + L.telemetry.w);
    const float gap_l = left_right + 4.0f * u;
    const float gap_r = L.status.x - 4.0f * u;

    const float line_px = 7.2f * u;
    const float line_track = 0.35f * u;
    float line_w = text_width_impl(line_sv, line_px, line_track, hud_atlas::Face::Display);
    // On tight windows with telemetry open, compact "LINKED" to "L" before hiding the banner.
    if (s.impact_flash <= 0.5 && s.combo > 0.0 && s.links > 0 && s.floor_changes > 0 &&
        line_w + 6.0f * u > gap_r - gap_l) {
        char* p = line_buf;
        *p++ = '+';
        p = append_with_commas(p, s.combo);
        p = append_sv(p, " X");
        p = append_fixed1(p, static_cast<std::size_t>(line_buf + sizeof(line_buf) - p), s.multiplier);
        p = append_sv(p, " ");
        p = append_ull(p, static_cast<unsigned long long>(s.links));
        p = append_sv(p, "L +");
        p = append_ull(p, static_cast<unsigned long long>(s.floor_changes));
        p = append_sv(p, "F");
        line_sv = {line_buf, static_cast<std::size_t>(p - line_buf)};
        L.banner_line.assign(line_sv.data(), line_sv.size());
        line_w = text_width_impl(line_sv, line_px, line_track, hud_atlas::Face::Display);
    }

    for (const float mul : {24.0f, 19.0f, 14.0f}) {
        const float title_px = mul * u;
        const float line_extra = line_sv.empty() ? 0.0f : 2.5f * u + line_px * 1.05f;
        const float title_w = text_width_impl(title_sv, title_px, 0.0f, hud_atlas::Face::Display);
        const float tw = std::max(title_w, line_w);
        const float bw = tw + 16.0f * u;
        const float bh = title_px * 0.92f + line_extra + 5.0f * u;
        const float centered_x = std::floor(0.5f * (W - bw));
        const float rx = (gap_r - gap_l >= bw) ? std::clamp(centered_x, gap_l, gap_r - bw) : centered_x;
        const HudRect r{rx, std::floor(0.19f * H), bw, bh};
        bool ok = r.x >= gap_l && r.x + r.w <= gap_r && r.y + r.h <= H - m;
        for (const HudRect& o : {L.help, L.chassis, L.tach, L.score, L.buttons[0], L.buttons[1],
                                 L.buttons[2], L.buttons[3], L.status, L.telemetry}) {
            ok = ok && !r.overlaps(o);
        }
        if (ok) {
            L.banner = r;
            L.banner_scale = title_px;
            L.banner_line_scale = line_px;
            break;
        }
    }
}

void arc_band(HudBatch& b, float cx, float cy, float ri, float ro, float a0, float a1, int segments,
              Rgba c) {
    if (segments <= 0 || ro <= ri) return;
    const float white_u = hud_atlas::kWhiteU;
    const float white_v = hud_atlas::kWhiteV;
    for (int i = 0; i < segments; ++i) {
        const float t0 = static_cast<float>(i) / static_cast<float>(segments);
        const float t1 = static_cast<float>(i + 1) / static_cast<float>(segments);
        const float b0 = a0 + (a1 - a0) * t0;
        const float b1 = a0 + (a1 - a0) * t1;
        const float c0 = std::cos(b0), s0 = std::sin(b0);
        const float c1 = std::cos(b1), s1 = std::sin(b1);
        b.quad_uv(cx + c0 * ri, cy + s0 * ri, cx + c0 * ro, cy + s0 * ro,
                  cx + c1 * ro, cy + s1 * ro, cx + c1 * ri, cy + s1 * ri,
                  white_u, white_v, white_u, white_v, c, 0.0f);
    }
}

void circle_fill(HudBatch& b, float cx, float cy, float r, Rgba c, int segments = 16) {
    if (r <= 0.0f) return;
    const float white_u = hud_atlas::kWhiteU;
    const float white_v = hud_atlas::kWhiteV;
    for (int i = 0; i < segments; ++i) {
        const float a0 = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(segments);
        const float a1 = 2.0f * kPi * static_cast<float>(i + 1) / static_cast<float>(segments);
        b.triangle_uv(cx, cy, cx + std::cos(a0) * r, cy + std::sin(a0) * r,
                      cx + std::cos(a1) * r, cy + std::sin(a1) * r, white_u, white_v, white_u,
                      white_v, white_u, white_v, c, 0.0f);
    }
}

float draw_text_centered(HudBatch& b, std::string_view s, float cx, float y, float px, Rgba c,
                         bool shadow = true, float tracking = 0.0f,
                         hud_atlas::Face face = hud_atlas::Face::Display) {
    const float w = HudBatch::text_width(s, px, tracking, face);
    b.text(s, std::floor(cx - 0.5f * w), y, px, c, shadow, tracking, face);
    return w;
}

float draw_text_right(HudBatch& b, std::string_view s, float right, float y, float px, Rgba c,
                      bool shadow = true, float tracking = 0.0f,
                      hud_atlas::Face face = hud_atlas::Face::Display) {
    const float w = HudBatch::text_width(s, px, tracking, face);
    b.text(s, right - w, y, px, c, shadow, tracking, face);
    return w;
}

float fit_text_px(std::string_view s, float max_px, float max_width, float min_px,
                  float tracking = 0.0f, hud_atlas::Face face = hud_atlas::Face::Display) {
    float px = max_px;
    while (px > min_px && HudBatch::text_width(s, px, tracking, face) > max_width) {
        px -= 0.25f;
    }
    return px;
}

void draw_plate(HudBatch& b, const HudRect& r, float cut, float u) {
    // One material-mode fill: the anodized graphite tile multiplies the dark plate colour.
    b.cut_rect_material(r.x, r.y, r.w, r.h, cut, kPlate, 56.0f * u);
    // Hairline cap along the top edge and a short signal-notch on the left.
    const float line = std::max(1.0f, std::floor(0.5f * u));
    b.rect(r.x + cut + 1.0f * u, r.y, std::max(0.0f, r.w - 2.0f * cut - 2.0f * u), line, kHair);
    b.rect(r.x, r.y + cut + 1.0f * u, line, std::max(0.0f, r.h - 2.0f * cut - 2.0f * u), kAccentSoft);
}

}  // namespace

bool HudBatch::Line::equals(std::string_view s) const noexcept {
    if (len != s.size()) return false;
    if (len == 0) return true;
    const char* data = len <= kInlineCap ? inline_buf.data() : overflow.data();
    return std::memcmp(data, s.data(), len) == 0;
}

void HudBatch::Line::assign(std::string_view s) {
    len = s.size();
    if (len <= kInlineCap) {
        if (len > 0) std::memcpy(inline_buf.data(), s.data(), len);
    } else {
        overflow.assign(s.data(), len);
    }
}

void HudBatch::clear() {
    verts.clear();
    lines_.clear();
    vertex_ = 0;
    line_ = 0;
    static_key_.valid = false;
    pre_count_ = 0;
    static_end_ = 0;
    static_line_end_ = 0;
    last_frame_verts_ = 0;
    static_revision_ = next_hud_revision();
}

void HudBatch::begin_frame() {
    vertex_ = 0;
    line_ = 0;
}

void HudBatch::end_frame() {
    verts.resize(vertex_);
    lines_.resize(line_);
    last_frame_verts_ = vertex_;
}

HudVertex* HudBatch::append(std::size_t count) {
    const std::size_t at = vertex_;
    vertex_ += count;
    if (verts.size() < vertex_) verts.resize(vertex_);
    return verts.data() + at;
}

void HudBatch::quad_uv(float x0, float y0, float x1, float y1, float x2, float y2, float x3,
                       float y3, float u0, float v0, float u1, float v1, Rgba c, float mode) {
    HudVertex* const v = append(6);
    v[0] = {x0, y0, c.r, c.g, c.b, c.a, u0, v0, mode};
    v[1] = {x1, y1, c.r, c.g, c.b, c.a, u1, v0, mode};
    v[2] = {x2, y2, c.r, c.g, c.b, c.a, u1, v1, mode};
    v[3] = v[0];
    v[4] = v[2];
    v[5] = {x3, y3, c.r, c.g, c.b, c.a, u0, v1, mode};
}

void HudBatch::quad(float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3,
                    Rgba c) {
    quad_uv(x0, y0, x1, y1, x2, y2, x3, y3, hud_atlas::kWhiteU, hud_atlas::kWhiteV,
            hud_atlas::kWhiteU, hud_atlas::kWhiteV, c, 0.0f);
}

void HudBatch::triangle(float x0, float y0, float x1, float y1, float x2, float y2, Rgba c) {
    triangle_uv(x0, y0, x1, y1, x2, y2, hud_atlas::kWhiteU, hud_atlas::kWhiteV,
                hud_atlas::kWhiteU, hud_atlas::kWhiteV, hud_atlas::kWhiteU, hud_atlas::kWhiteV, c,
                0.0f);
}

void HudBatch::triangle_uv(float x0, float y0, float x1, float y1, float x2, float y2, float u0,
                           float v0, float u1, float v1, float u2, float v2, Rgba c, float mode) {
    HudVertex* const v = append(3);
    v[0] = {x0, y0, c.r, c.g, c.b, c.a, u0, v0, mode};
    v[1] = {x1, y1, c.r, c.g, c.b, c.a, u1, v1, mode};
    v[2] = {x2, y2, c.r, c.g, c.b, c.a, u2, v2, mode};
}

void HudBatch::rect(float x, float y, float w, float h, Rgba c) {
    if (w <= 0.0f || h <= 0.0f) return;
    quad(x, y, x + w, y, x + w, y + h, x, y + h, c);
}

void HudBatch::rect_material(float x, float y, float w, float h, Rgba c, float tile_px) {
    if (w <= 0.0f || h <= 0.0f || tile_px <= 0.0f) return;
    const float u0 = x / tile_px;
    const float v0 = y / tile_px;
    const float u1 = (x + w) / tile_px;
    const float v1 = (y + h) / tile_px;
    quad_uv(x, y, x + w, y, x + w, y + h, x, y + h, u0, v0, u1, v1, c, 1.0f);
}

void HudBatch::cut_rect(float x, float y, float w, float h, float cut, Rgba c) {
    if (w <= 0.0f || h <= 0.0f) return;
    const float q = std::clamp(cut, 0.0f, 0.5f * std::min(w, h));
    const float px[6] = {x, x + w - q, x + w, x + w, x + q, x};
    const float py[6] = {y, y, y + q, y + h, y + h, y + h - q};
    for (int i = 1; i + 1 < 6; ++i) {
        triangle(px[0], py[0], px[i], py[i], px[i + 1], py[i + 1], c);
    }
}

void HudBatch::cut_rect_material(float x, float y, float w, float h, float cut, Rgba c,
                                 float tile_px) {
    if (w <= 0.0f || h <= 0.0f || tile_px <= 0.0f) return;
    const float q = std::clamp(cut, 0.0f, 0.5f * std::min(w, h));
    const float px[6] = {x, x + w - q, x + w, x + w, x + q, x};
    const float py[6] = {y, y, y + q, y + h, y + h, y + h - q};
    for (int i = 1; i + 1 < 6; ++i) {
        triangle_uv(px[0], py[0], px[i], py[i], px[i + 1], py[i + 1], px[0] / tile_px, py[0] / tile_px,
                    px[i] / tile_px, py[i] / tile_px, px[i + 1] / tile_px, py[i + 1] / tile_px, c, 1.0f);
    }
}

void HudBatch::line(float x0, float y0, float x1, float y1, float thickness, Rgba c) {
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len < 1e-5f || thickness <= 0.0f) return;
    const float nx = -dy / len * 0.5f * thickness;
    const float ny = dx / len * 0.5f * thickness;
    quad(x0 + nx, y0 + ny, x1 + nx, y1 + ny, x1 - nx, y1 - ny, x0 - nx, y0 - ny, c);
}

float HudBatch::text_width(std::string_view s, float px, float tracking, hud_atlas::Face face) {
    return text_width_impl(s, px, tracking, face);
}

float HudBatch::text(std::string_view s, float x, float y, float px, Rgba c, bool shadow,
                     float tracking, hud_atlas::Face face) {
    if (line_ == lines_.size()) lines_.emplace_back();
    Line& line = lines_[line_++];
    const auto face_u8 = static_cast<std::uint8_t>(face);
    if (line.begin == vertex_ && line.end > line.begin && line.x == x && line.y == y &&
        line.px == px && line.colour == c && line.shadow == shadow && line.tracking == tracking &&
        line.face == face_u8 && line.equals(s)) {
        vertex_ = line.end;
        return line.width;
    }
    line.begin = vertex_;
    if (s.empty()) {
        line.end = vertex_;
        line.width = 0.0f;
        line.assign(s);
        line.x = x;
        line.y = y;
        line.px = px;
        line.tracking = tracking;
        line.colour = c;
        line.shadow = shadow;
        line.face = face_u8;
        return 0.0f;
    }
    const float w = glyphs(s, x, y, px, c, tracking, face, shadow);
    line.width = w;
    line.end = vertex_;
    line.assign(s);
    line.x = x;
    line.y = y;
    line.px = px;
    line.tracking = tracking;
    line.colour = c;
    line.shadow = shadow;
    line.face = face_u8;
    return w;
}

float HudBatch::glyphs(std::string_view s, float x, float y, float px, Rgba c, float tracking,
                       hud_atlas::Face face, bool shadow) {
    if (px <= 0.0f) return 0.0f;
    const float ascent = hud_atlas::kAscent[static_cast<std::size_t>(face)] * px;
    const float baseline = y + ascent;
    const float shadow_off = std::max(1.0f, std::floor(px * 0.055f));
    const Rgba shadow_col{0.0f, 0.0f, 0.0f, 0.55f * c.a};
    float pen = x;
    std::size_t i = 0;
    std::size_t count = 0;
    while (i < s.size()) {
        const std::uint32_t cp = next_codepoint(s, i);
        const hud_atlas::Glyph* g = lookup_glyph(face, cp);
        if (g == nullptr) {
            pen += 0.50f * px + (count > 0 ? tracking : 0.0f);
            ++count;
            continue;
        }
        if (count > 0) pen += tracking;
        const float gx = pen + g->bearing_x * px;
        const float gy = baseline - g->bearing_y * px;
        const float gw = g->width * px;
        const float gh = g->height * px;
        if (gw > 0.0f && gh > 0.0f && g->u1 > g->u0 && g->v1 > g->v0) {
            if (shadow) {
                HudVertex* const v = append(6);
                const float sx = gx + shadow_off;
                const float sy = gy + shadow_off;
                v[0] = {sx, sy, shadow_col.r, shadow_col.g, shadow_col.b, shadow_col.a, g->u0, g->v0, 0.0f};
                v[1] = {sx + gw, sy, shadow_col.r, shadow_col.g, shadow_col.b, shadow_col.a, g->u1, g->v0, 0.0f};
                v[2] = {sx + gw, sy + gh, shadow_col.r, shadow_col.g, shadow_col.b, shadow_col.a, g->u1, g->v1, 0.0f};
                v[3] = v[0];
                v[4] = v[2];
                v[5] = {sx, sy + gh, shadow_col.r, shadow_col.g, shadow_col.b, shadow_col.a, g->u0, g->v1, 0.0f};
            }
            HudVertex* const v = append(6);
            v[0] = {gx, gy, c.r, c.g, c.b, c.a, g->u0, g->v0, 0.0f};
            v[1] = {gx + gw, gy, c.r, c.g, c.b, c.a, g->u1, g->v0, 0.0f};
            v[2] = {gx + gw, gy + gh, c.r, c.g, c.b, c.a, g->u1, g->v1, 0.0f};
            v[3] = v[0];
            v[4] = v[2];
            v[5] = {gx, gy + gh, c.r, c.g, c.b, c.a, g->u0, g->v1, 0.0f};
        }
        pen += g->advance * px;
        ++count;
    }
    return pen - x;
}

float HudBatch::icon(hud_atlas::Icon id, float x, float y, float px, Rgba c) {
    const std::size_t idx = static_cast<std::size_t>(id);
    if (idx >= std::size(hud_atlas::kIcons) || px <= 0.0f) return 0.0f;
    const hud_atlas::IconBox& b = hud_atlas::kIcons[idx];
    quad_uv(x, y, x + px, y, x + px, y + px, x, y + px, b.u0, b.v0, b.u1, b.v1, c, 0.0f);
    return px;
}

int hud_scale(std::uint32_t w, std::uint32_t h) {
    const int by_height = static_cast<int>(h / 300u);
    const int by_width = static_cast<int>(w / 330u);
    return std::clamp(std::min(by_height, by_width), 1, 10);
}

std::vector<HudRect> HudLayout::panels() const {
    std::vector<HudRect> out{score, telemetry, status, chassis, tach, help, banner};
    out.insert(out.end(), buttons.begin(), buttons.end());
    return out;
}

double session_best(double previous, double best_combo, double running_combo) {
    double best = std::isfinite(previous) ? std::max(previous, 0.0) : 0.0;
    if (std::isfinite(best_combo)) best = std::max(best, best_combo);
    if (std::isfinite(running_combo)) best = std::max(best, running_combo);
    return best;
}

HudButton hud_hit(const HudLayout& l, float x, float y) {
    for (std::size_t i = 0; i < l.buttons.size(); ++i) {
        if (l.buttons[i].contains(x, y)) return static_cast<HudButton>(i);
    }
    return HudButton::None;
}

HudLayout hud_layout(const HudState& s, std::uint32_t w, std::uint32_t h) {
    HudLayout L{};
    if (w == 0 || h == 0) return L;
    compute_static_layout(L, s, w, h);
    update_banner_layout(L, s, w, h);
    return L;
}

const HudLayout& build_hud_cached(HudBatch& b, const HudState& s, std::uint32_t w,
                                  std::uint32_t h) {
    if (w == 0 || h == 0) {
        b.cached_layout_ = HudLayout{};
        b.begin_frame();
        b.pre_count_ = 0;
        b.static_end_ = 0;
        b.static_line_end_ = 0;
        b.static_key_.valid = false;
        b.end_frame();
        b.static_revision_ = next_hud_revision();
        return b.cached_layout_;
    }

    const bool has_pre = s.impact_flash > 0.0;
    const std::string_view cam_sv = safe_sv(s.camera_name);
    const std::string_view lvl_sv = safe_sv(s.level_name);
    const std::string_view fcode_sv = safe_sv(s.floor_code);
    const std::string_view paint_sv = safe_sv(s.paint_name);
    const std::string_view diff_sv = safe_sv(s.diff_name);
    const std::string_view map_sv = safe_sv(s.engine_map_name);

    const auto& k = b.static_key_;
    const bool static_unchanged =
        k.valid && b.verts.size() == b.last_frame_verts_ && k.w == w && k.h == h &&
        k.has_pre == has_pre && k.show_help == s.show_help && k.show_telemetry == s.show_telemetry &&
        k.paused == s.paused && k.muted == s.muted && k.audio_available == s.audio_available &&
        k.assist == s.assist && k.controller == s.controller && k.manual == s.manual &&
        k.handbrake == s.handbrake && k.physics_hz == s.physics_hz &&
        k.camera_name == cam_sv && k.level_name == lvl_sv && k.floor_code == fcode_sv &&
        k.on_ramp == s.on_ramp && k.paint_name == paint_sv && k.diff_name == diff_sv &&
        k.engine_map_name == map_sv;

    const float W = static_cast<float>(w);
    const float H = static_cast<float>(h);

    if (!static_unchanged) {
        compute_static_layout(b.cached_layout_, s, w, h);
        b.static_key_.valid = true;
        b.static_key_.w = w;
        b.static_key_.h = h;
        b.static_key_.has_pre = has_pre;
        b.static_key_.show_help = s.show_help;
        b.static_key_.show_telemetry = s.show_telemetry;
        b.static_key_.paused = s.paused;
        b.static_key_.muted = s.muted;
        b.static_key_.audio_available = s.audio_available;
        b.static_key_.assist = s.assist;
        b.static_key_.controller = s.controller;
        b.static_key_.manual = s.manual;
        b.static_key_.handbrake = s.handbrake;
        b.static_key_.physics_hz = s.physics_hz;
        b.static_key_.camera_name.assign(cam_sv.data(), cam_sv.size());
        b.static_key_.level_name.assign(lvl_sv.data(), lvl_sv.size());
        b.static_key_.floor_code.assign(fcode_sv.data(), fcode_sv.size());
        b.static_key_.on_ramp = s.on_ramp;
        b.static_key_.paint_name.assign(paint_sv.data(), paint_sv.size());
        b.static_key_.diff_name.assign(diff_sv.data(), diff_sv.size());
        b.static_key_.engine_map_name.assign(map_sv.data(), map_sv.size());

        const HudLayout& L = b.cached_layout_;
        const float u = L.u;
        const float m = L.m;

        b.begin_frame();
        if (has_pre) {
            b.rect(0, 0, W, H, {0.8f, 0.05f, 0.02f, static_cast<float>(0.22 * s.impact_flash)});
        }
        b.pre_count_ = b.vertex_;

        // ---- 1. controls card (bottom-left, static) -------------------------------------------
        if (L.help.visible()) {
            draw_plate(b, L.help, 3.0f * u, u);
            const float x0 = L.help.x + 5.0f * u;
            const float y0 = L.help.y + 3.0f * u;
            const float step = 9.2f * u;
            float y = y0;
            const float hdr_px = 7.0f * u;
            const float hw = b.text("CONTROLS", x0, y, hdr_px, kWhite, false, 0.5f * u);
            b.text("操作", x0 + hw + 3.0f * u, y + 0.4f * u, 6.2f * u, kSand, false, 0.0f,
                   hud_atlas::Face::Serif);
            y += step;
            const float key_px = 6.6f * u;
            const float act_px = 6.6f * u;
            const float avail = L.help.w - 10.0f * u;
            const float col_r = x0 + 0.53f * avail;
            struct HelpRow { const char* key; const char* act; };
            const HelpRow left_rows[3]{{"W/S", "THROTTLE / BRAKE"}, {"A/D", "STEER"}, {"Q/E", "SHIFT"}};
            const HelpRow right_rows[3]{{"SPACE", "HANDBRAKE"}, {"SHIFT", "CLUTCH KICK"}, {"T", "AUTO / MANUAL"}};
            for (int i = 0; i < 3; ++i) {
                b.text(left_rows[i].key, x0, y, key_px, kWhite, false);
                b.text(left_rows[i].act, x0 + 16.0f * u, y, act_px, kDim, false, 0.15f * u);
                b.text(right_rows[i].key, col_r, y, key_px, kWhite, false);
                b.text(right_rows[i].act, col_r + 22.0f * u, y, act_px, kDim, false, 0.15f * u);
                y += step;
            }
            const float foot_px = 5.1f * u;
            const Rgba foot_c{0.72f, 0.74f, 0.69f, 0.92f};
            const std::string_view foot =
                "R RESET  C CAM  V DIFF  B MAP  G DATA  H HIDE  P PAUSE";
            b.text(foot, x0, y, foot_px, foot_c, false, 0.05f * u, hud_atlas::Face::Mono);
            y += 6.8f * u;
            const float foot2_px = 4.4f * u;
            const std::string_view foot2 =
                "L LIGHTS  K PAINT  X ASSIST  M MUTE  N LEVEL  F FULL  ,/. LOOK  -/= ZOOM  0 FIT";
            if (HudBatch::text_width(foot2, foot2_px, 0.0f, hud_atlas::Face::Mono) <= avail) {
                b.text(foot2, x0, y, foot2_px, foot_c, false, 0.0f, hud_atlas::Face::Mono);
            } else {
                const std::string_view short2 =
                    "L LIGHTS  K PAINT  X ASSIST  M MUTE  N LEVEL  F FULL";
                b.text(short2, x0, y, foot2_px, foot_c, false, 0.0f, hud_atlas::Face::Mono);
            }
        }

        // ---- 2. utility buttons (clickable: main hit-tests the same rects) ---------------------
        for (std::size_t i = 0; i < L.buttons.size(); ++i) {
            const HudRect& r = L.buttons[i];
            const auto id = static_cast<HudButton>(i);
            const bool active = (id == HudButton::Mute && s.muted) || (id == HudButton::Pause && s.paused);
            b.cut_rect(r.x, r.y, r.w, r.h, 2.2f * u, kPlateSoft);
            const float line = std::max(1.0f, std::floor(0.5f * u));
            b.rect(r.x + 2.2f * u, r.y + r.h - line, std::max(0.0f, r.w - 4.4f * u), line,
                   active ? kAccent : kTrack);
            const std::string_view label = button_label(id, s);
            const float label_px = 6.7f * u;
            const float lw = HudBatch::text_width(label, label_px);
            const float icon_px = 8.0f * u;
            const float gap = 2.0f * u;
            const bool with_icon = (icon_px + gap + lw + 5.0f * u) <= r.w;
            const Rgba fg = active ? kAccent : kWhite;
            if (with_icon) {
                const float total = icon_px + gap + lw;
                const float x = r.x + std::floor(0.5f * (r.w - total));
                b.icon(button_icon(id, s), x, r.y + 0.5f * (r.h - line - icon_px) - 0.2f * u, icon_px, fg);
                b.text(label, x + icon_px + gap, r.y + 0.5f * (r.h - line - label_px) - 0.4f * u,
                       label_px, fg, false);
            } else {
                const float px = fit_text_px(label, label_px, r.w - 4.0f * u, 4.6f * u);
                draw_text_centered(b, label, r.x + 0.5f * r.w, r.y + 0.5f * (r.h - line - px) - 0.4f * u,
                                   px, fg, false);
            }
        }

        // ---- 3. course identity header (top-left) ---------------------------------------------
        {
            const std::string_view code = fcode_sv.empty() ? std::string_view("FD3S") : fcode_sv;
            const float tab_px = 9.0f * u;
            const float tab_w = HudBatch::text_width(code, tab_px) + 8.0f * u;
            const float tab_h = 17.0f * u;
            b.cut_rect(m, m, tab_w, tab_h, 2.6f * u, kAccent);
            const float code_w = HudBatch::text_width(code, tab_px);
            b.text(code, m + std::floor(0.5f * (tab_w - code_w)), m + 3.0f * u, tab_px, kInk, false,
                   0.3f * u);
            const float cx = m + tab_w + 5.0f * u;
            const std::string_view lvl = lvl_sv.empty() ? std::string_view("NIGHT SHIFT") : lvl_sv;
            b.text(lvl, cx, m - 1.0f * u, 14.0f * u, kWhite, true, 0.3f * u);
            const std::string_view jp = japanese_course(lvl_sv);
            if (!jp.empty()) {
                const float jw = b.text(jp, cx, m + 13.5f * u, 6.8f * u, kSand, false, 0.9f * u,
                                        hud_atlas::Face::Serif);
                b.text("/ FD3S / 13B-REW", cx + jw + 3.5f * u, m + 14.8f * u, 5.0f * u, kDim, false,
                       0.35f * u, hud_atlas::Face::Mono);
            } else {
                b.text("MAZDA RX-7 FD3S / 13B-REW", cx, m + 14.8f * u, 5.0f * u, kDim, false,
                       0.35f * u, hud_atlas::Face::Mono);
            }
        }

        // ---- 4. score plate (static parts) ------------------------------------------------------
        {
            const HudRect& r = L.score;
            draw_plate(b, r, 4.5f * u, u);
            const float x0 = r.x + 6.0f * u;
            const float x1 = r.x + r.w - 6.0f * u;
            b.text("DRIFT SCORE", x0, r.y + 5.0f * u, 5.8f * u, kDim, false, 0.6f * u,
                   hud_atlas::Face::Mono);
            b.text("SLIP", x0, r.y + 40.5f * u, 5.8f * u, kDim, false, 0.6f * u,
                   hud_atlas::Face::Mono);
            // Gauge ticks, centre notch and baseline track.
            const HudRect& sg = L.slip;
            b.rect(sg.x, sg.y, sg.w, sg.h, kTrack);
            for (int i = 0; i <= 8; ++i) {
                const float tx = sg.x + sg.w * static_cast<float>(i) / 8.0f;
                const bool major = (i == 0 || i == 4 || i == 8);
                b.rect(tx - 0.5f * u, sg.y + sg.h + 1.2f * u, std::max(1.0f, 0.5f * u),
                       (major ? 3.0f : 1.8f) * u, major ? kHair : kTrack);
            }
            b.rect(sg.x + std::floor(0.5f * sg.w), sg.y - 1.2f * u, std::max(1.0f, std::floor(0.5f * u)),
                   sg.h + 2.4f * u, kWhite);
            b.text("TOTAL", x0, r.y + 55.5f * u, 5.4f * u, kDim, false, 0.55f * u,
                   hud_atlas::Face::Mono);
            draw_text_right(b, "BEST", x1, r.y + 55.5f * u, 5.4f * u, kDim, false, 0.55f * u,
                            hud_atlas::Face::Mono);
        }

        // ---- 5. session metadata (static lines) -------------------------------------------------
        {
            const std::vector<StatusLine> lines = static_status_lines(s, L.status_compact);
            const float stat_px = kStatusPxMul * u;
            const float stat_track = kStatusTrackMul * u;
            const float stat_step = kStatusStepMul * u;
            const float right = W - m - 2.0f * u;
            float y = m + stat_step;
            for (const StatusLine& l : lines) {
                draw_text_right(b, l.text, right, y, stat_px, l.colour, true, stat_track);
                y += stat_step;
            }
        }

        // ---- 6. chassis / G strip (static parts) -----------------------------------------------
        if (L.chassis.visible()) {
            const HudRect& c = L.chassis;
            draw_plate(b, c, 3.2f * u, u);
            b.text("LOAD", c.x + 5.0f * u, c.y + 4.0f * u, 5.2f * u, kDim, false, 0.5f * u,
                   hud_atlas::Face::Mono);
            const float gs = 21.0f * u;
            const float gx = c.x + c.w - 5.0f * u - gs;
            const float gy = c.y + 9.0f * u;
            draw_text_centered(b, "G", gx + 0.5f * gs, c.y + 4.0f * u, 5.2f * u, kDim, false, 0.5f * u,
                               hud_atlas::Face::Mono);
            b.rect(gx, gy, gs, gs, kTrack);
            const float line = std::max(1.0f, std::floor(0.5f * u));
            b.rect(gx + 0.5f * gs - 0.5f * line, gy, line, gs, kPlate);
            b.rect(gx, gy + 0.5f * gs - 0.5f * line, gs, line, kPlate);
            const float body_w = 8.0f * u;
            const float body_h = 18.0f * u;
            const float bx = c.x + 0.22f * c.w;
            const float by = c.y + 9.0f * u;
            b.rect(bx, by, body_w, body_h, kTrack);
            b.rect(bx + 1.8f * u, by - 1.8f * u, body_w - 3.6f * u, 1.8f * u, kHair);
            b.rect(bx + 1.8f * u, by + body_h, body_w - 3.6f * u, 1.8f * u, kHair);
            b.rect(bx + 1.2f * u, by + 4.5f * u, body_w - 2.4f * u, 2.4f * u, kPlate);
            b.rect(bx + 1.2f * u, by + body_h - 6.8f * u, body_w - 2.4f * u, 2.4f * u, kPlate);
        }

        // ---- 7. instrument cluster (static parts) -----------------------------------------------
        {
            const HudRect& t = L.tach;
            draw_plate(b, t, 4.5f * u, u);
            const TachGeom g = tach_geom(L);
            const float lx = t.x + 5.0f * u;
            const float mode_y = t.y + t.h - 29.0f * u;
            const float bar_y = t.y + t.h - 11.0f * u;
            const float bar_w = g.left_w - 10.0f * u;
            b.rect(lx, bar_y, bar_w, 3.0f * u, kTrack);
            b.line(t.x + g.left_w, t.y + 6.0f * u, t.x + g.left_w, t.y + t.h - 6.0f * u,
                   std::max(1.0f, std::floor(0.5f * u)), kHair);
            // Dial ring, static ticks, numerals and redline.
            constexpr float a0 = 2.44346095f;  // 140 deg (screen coordinates)
            constexpr float sweep = 4.53785606f;  // 260 deg
            arc_band(b, g.cx, g.cy, g.R - 0.6f * u, g.R, a0, a0 + sweep, 64, kTrack);
            for (int i = 0; i <= 36; ++i) {
                const float f = static_cast<float>(i) / 36.0f;
                const float a = a0 + sweep * f;
                const bool major = (i % 4 == 0);
                const float ri = g.R - (major ? 5.2f : 3.0f) * u;
                const float ro = g.R - 1.0f * u;
                b.line(g.cx + std::cos(a) * ri, g.cy + std::sin(a) * ri,
                       g.cx + std::cos(a) * ro, g.cy + std::sin(a) * ro,
                       (major ? 1.4f : 0.7f) * u, major ? kWhite : kDim);
            }
            const double red_frac = std::clamp(s.redline / std::max(s.rpm_max, 1.0), 0.0, 1.0);
            if (red_frac < 0.999) {
                arc_band(b, g.cx, g.cy, g.R - 2.4f * u, g.R - 1.0f * u,
                         a0 + sweep * static_cast<float>(red_frac), a0 + sweep, 24, kRed);
            }
            if (u >= 1.5f) {
                const float num_px = 5.0f * u;
                for (int i = 0; i <= 9; ++i) {
                    const float f = static_cast<float>(i) / 9.0f;
                    const float a = a0 + sweep * f;
                    const float rr = g.R * 0.69f;
                    const std::string_view ns = i == 0 ? "0" : (i == 1 ? "1" : (i == 2 ? "2" : (i == 3 ? "3" :
                        (i == 4 ? "4" : (i == 5 ? "5" : (i == 6 ? "6" : (i == 7 ? "7" : (i == 8 ? "8" : "9"))))))));
                    draw_text_centered(b, ns, g.cx + std::cos(a) * rr, g.cy + std::sin(a) * rr - 0.56f * num_px,
                                       num_px, i >= 8 ? kRed : kDim, false, 0.0f, hud_atlas::Face::Mono);
                }
            }
            draw_text_centered(b, "RPM", g.cx, g.cy + g.R * 0.60f + 2.0f * u,
                               std::clamp(g.R * 0.12f, 4.8f * u, 5.8f * u), kDim, false, 0.35f * u,
                               hud_atlas::Face::Mono);
            draw_text_centered(b, "SPEED / KM/H", lx, t.y + 5.0f * u, 5.2f * u, kDim, false, 0.35f * u,
                               hud_atlas::Face::Mono);
            draw_text_right(b, "GEAR", t.x + g.left_w - 5.0f * u, t.y + 5.0f * u, 5.2f * u, kDim, false,
                            0.35f * u, hud_atlas::Face::Mono);
            const std::string_view mode = s.handbrake ? "HANDBRAKE" : (s.manual ? "MANUAL" : "AUTO");
            b.text(mode, lx, mode_y, 6.8f * u, s.handbrake ? kRed : kDim, false, 0.35f * u,
                   hud_atlas::Face::Display);
            const float eng_w = HudBatch::text_width("13B-REW", 5.0f * u, 0.25f * u, hud_atlas::Face::Mono);
            if (6.8f * u * 3.5f + eng_w < g.left_w - 10.0f * u) {
                draw_text_right(b, "13B-REW", t.x + g.left_w - 5.0f * u, mode_y + 1.0f * u, 5.0f * u, kDim,
                                false, 0.25f * u, hud_atlas::Face::Mono);
            }
            b.text("BOOST", lx, t.y + t.h - 19.0f * u, 5.0f * u, kDim, false, 0.35f * u,
                   hud_atlas::Face::Mono);
        }

        // ---- 8. telemetry panel (static backdrop, appended at end of static section) ------------
        if (L.telemetry.visible()) {
            const HudRect& r = L.telemetry;
            draw_plate(b, r, 4.5f * u, u);
            const TelemetryGeom tg = telemetry_geom(L);
            b.text("TELEMETRY", tg.x0, r.y + 4.5f * u, 7.6f * u, kWhite, false, 0.45f * u);
            draw_text_right(b, "計器", tg.x1, r.y + 5.2f * u, 6.6f * u, kSand, false, 0.5f * u,
                            hud_atlas::Face::Serif);
            const float line = std::max(1.0f, std::floor(0.5f * u));
            b.rect(tg.x0, r.y + 15.0f * u, tg.x1 - tg.x0, line, kHair);
            const float hdr_px = 5.0f * u;
            const float htrk = 0.3f * u;
            b.text("KN", tg.load_x, r.y + 18.0f * u, hdr_px, kDim, false, htrk, hud_atlas::Face::Mono);
            b.text("GRIP", tg.bar_x, r.y + 18.0f * u, hdr_px, kDim, false, htrk, hud_atlas::Face::Mono);
            draw_text_right(b, "DEG", tg.slip_x, r.y + 18.0f * u, hdr_px, kDim, false, htrk,
                            hud_atlas::Face::Mono);
            static constexpr std::string_view kWheelNames[4] = {"FL", "FR", "RL", "RR"};
            for (std::size_t i = 0; i < 4; ++i) {
                const float y = tg.rows_y + static_cast<float>(i) * 11.2f * u;
                b.text(kWheelNames[i], tg.x0, y, 6.8f * u, kWhite, false);
                b.rect(tg.bar_x, y + 2.0f * u, tg.bar_w, 5.5f * u, kTrack);
            }
            b.rect(tg.x0, r.y + r.h - 23.5f * u, tg.x1 - tg.x0, line, kHair);
        }

        b.static_end_ = b.vertex_;
        b.static_line_end_ = b.line_;
        b.static_revision_ = next_hud_revision();
        b.cached_fps_y_ = m;
        b.cached_score_x_ = m;
    } else {
        if (has_pre) {
            b.vertex_ = 0;
            b.rect(0, 0, W, H, {0.8f, 0.05f, 0.02f, static_cast<float>(0.22 * s.impact_flash)});
        }
        b.vertex_ = b.static_end_;
        b.line_ = b.static_line_end_;
    }

    HudLayout& L = b.cached_layout_;
    update_banner_layout(L, s, w, h);
    const float u = L.u;
    const float m = L.m;
    char buf[128];

    // ---- dynamic 1: FPS line (top-right) --------------------------------------------------------
    {
        char fps_buf[64];
        const std::string_view fps_sv = format_fps_line(fps_buf, s.fps, s.physics_hz);
        draw_text_right(b, fps_sv, W - m - 2.0f * u, b.cached_fps_y_, kFpsPxMul * u, kDim, true, 0.0f,
                        hud_atlas::Face::Mono);
    }

    // ---- dynamic 2: score values, slip gauge & state --------------------------------------------
    {
        const HudRect& r = L.score;
        const float x0 = r.x + 6.0f * u;
        const float x1 = r.x + r.w - 6.0f * u;
        const std::string_view state_sv = s.drifting ? (s.near_pillar ? "PILLAR" : "DRIFTING")
                                                     : (s.combo > 0.0 ? "LINKING" : "READY");
        draw_text_right(b, state_sv, x1, r.y + 5.0f * u, 5.8f * u, s.drifting ? kAmber : kFaint, false,
                        0.6f * u, hud_atlas::Face::Mono);
        {
            char* p = append_with_commas(buf, s.combo);
            const std::string_view combo_sv{buf, static_cast<std::size_t>(p - buf)};
            char* q = buf + 64;
            *q++ = 'x';
            q = append_fixed1(q, 32, std::isfinite(s.multiplier) ? std::max(s.multiplier, 0.0) : 1.0);
            const std::string_view mult_sv{buf + 64, static_cast<std::size_t>(q - (buf + 64))};
            const float mult_px = 9.0f * u;
            const float mult_w = HudBatch::text_width(mult_sv, mult_px);
            const float avail = std::max(12.0f * u, x1 - x0 - mult_w - 3.0f * u);
            const float combo_px = fit_text_px(combo_sv, 24.0f * u, avail, 10.0f * u);
            b.text(combo_sv, x0, r.y + 10.0f * u, combo_px, s.combo > 0.0 ? kWhite : kDim, true);
            draw_text_right(b, mult_sv, x1, r.y + 20.0f * u, mult_px,
                            s.multiplier > 1.0 ? kAmber : kDim, true);
        }
        const double slip = std::isfinite(s.slip_deg) ? s.slip_deg : 0.0;
        {
            char* p = append_fixed0(buf, sizeof(buf), std::min(std::abs(slip), 179.0));
            *p++ = ' ';
            // Use the degree glyph U+00B0.
            p = append_sv(p, "\xC2\xB0");
            if (slip > 0.5) p = append_sv(p, " L");
            else if (slip < -0.5) p = append_sv(p, " R");
            draw_text_right(b, {buf, static_cast<std::size_t>(p - buf)}, x1, r.y + 40.5f * u, 6.2f * u,
                            s.drifting ? kWhite : kDim, false, 0.25f * u, hud_atlas::Face::Mono);
        }
        {
            const HudRect& sg = L.slip;
            const float mid = sg.x + std::floor(0.5f * sg.w);
            const float half = static_cast<float>(std::clamp(std::abs(slip) / 90.0, 0.0, 1.0)) * 0.5f * sg.w;
            const Rgba fc = s.drifting ? kAmber : kDim;
            if (slip > 0.0) b.rect(mid - half, sg.y, half, sg.h, fc);
            else if (slip < 0.0) b.rect(mid, sg.y, half, sg.h, fc);
            else b.rect(mid, sg.y, 0.0f, sg.h, fc);
        }
        {
            const float half_w = 0.5f * (x1 - x0) - 2.0f * u;
            char* p = append_with_commas(buf, s.total);
            const std::string_view sv{buf, static_cast<std::size_t>(p - buf)};
            const float px = fit_text_px(sv, 9.0f * u, half_w, 5.4f * u);
            b.text(sv, x0, r.y + 61.5f * u, px, kWhite, false);
        }
        {
            const float half_w = 0.5f * (x1 - x0) - 2.0f * u;
            char* p = append_with_commas(buf, s.best);
            const std::string_view sv{buf, static_cast<std::size_t>(p - buf)};
            const float px = fit_text_px(sv, 9.0f * u, half_w, 5.4f * u);
            draw_text_right(b, sv, x1, r.y + 61.5f * u, px, kDim, false);
        }
    }

    // ---- dynamic 3: chassis loads and G-ball -----------------------------------------------------
    if (L.chassis.visible()) {
        const HudRect& c = L.chassis;
        const float body_w = 8.0f * u;
        const float body_h = 18.0f * u;
        const float bx = c.x + 0.22f * c.w;
        const float by = c.y + 9.0f * u;
        const float pad_w = 5.0f * u;
        const float pad_h = 7.0f * u;
        const std::array<std::array<float, 2>, 4> at{{{bx - pad_w - 1.2f * u, by},
                                                       {bx + body_w + 1.2f * u, by},
                                                       {bx - pad_w - 1.2f * u, by + body_h - pad_h},
                                                       {bx + body_w + 1.2f * u, by + body_h - pad_h}}};
        for (std::size_t i = 0; i < 4; ++i) {
            b.rect(at[i][0], at[i][1], pad_w, pad_h, load_colour(s.wheels[i].load_n, s.load_ref_n));
        }
        const float gs = 21.0f * u;
        const float gx = c.x + c.w - 5.0f * u - gs;
        const float gy = c.y + 9.0f * u;
        auto g = [](double v) { return std::isfinite(v) ? std::clamp(v / 1.2, -1.0, 1.0) : 0.0; };
        const double glat = g(s.accel_lat_g);
        const double glon = g(s.accel_long_g);
        const float ball = 4.0f * u;
        const float ox = static_cast<float>(glat) * 0.5f * (gs - ball);
        const float oy = static_cast<float>(glon) * 0.5f * (gs - ball);
        const double gmag_sq = glat * glat + glon * glon;
        const float bx0 = gx + 0.5f * (gs - ball) + ox;
        const float by0 = gy + 0.5f * (gs - ball) + oy;
        b.rect(bx0, by0, ball, ball, gmag_sq > 0.85 * 0.85 ? kAmber : kWhite);
    }

    // ---- dynamic 4: instrument cluster readouts, tach arc & needle -------------------------------
    {
        const HudRect& t = L.tach;
        const TachGeom g = tach_geom(L);
        const float lx = t.x + 5.0f * u;
        const double frac = std::clamp(s.rpm / std::max(s.rpm_max, 1.0), 0.0, 1.0);
        const bool limiter = s.rpm > s.redline;
        const double t_pos = std::max(s.time_s, 0.0) * 8.0;
        const bool blink_on = (t_pos - std::floor(t_pos)) < 0.5;
        const bool limiter_lit = limiter && blink_on;
        constexpr float a0 = 2.44346095f;
        constexpr float sweep = 4.53785606f;
        // Active sweep arc.
        const float cur_end = a0 + sweep * static_cast<float>(frac);
        if (frac > 0.002) {
            const float red_start = a0 + sweep * static_cast<float>(std::clamp(s.redline / std::max(s.rpm_max, 1.0), 0.0, 1.0));
            if (cur_end > red_start) {
                const float mid = std::clamp(red_start, a0, cur_end);
                if (mid > a0 + 0.01f) {
                    arc_band(b, g.cx, g.cy, g.R - 2.3f * u, g.R - 1.0f * u, a0, mid,
                             std::max(1, static_cast<int>(std::lround(48.0f * (mid - a0) / sweep))),
                             limiter_lit ? kRed : kAccent);
                }
                if (cur_end > mid + 0.01f) {
                    arc_band(b, g.cx, g.cy, g.R - 2.3f * u, g.R - 1.0f * u, mid, cur_end,
                             std::max(1, static_cast<int>(std::lround(48.0f * (cur_end - mid) / sweep))), kRed);
                }
            } else {
                arc_band(b, g.cx, g.cy, g.R - 2.3f * u, g.R - 1.0f * u, a0, cur_end,
                         std::max(1, static_cast<int>(std::lround(48.0f * (cur_end - a0) / sweep))),
                         limiter_lit ? kRed : kAccent);
            }
        }
        // Needle and hub.
        const float na = a0 + sweep * static_cast<float>(frac);
        const Rgba needle_c = limiter_lit ? kRed : kWhite;
        const float nx = g.cx + std::cos(na) * g.R * 0.74f;
        const float ny = g.cy + std::sin(na) * g.R * 0.74f;
        b.line(g.cx, g.cy, nx, ny, 1.8f * u, needle_c);
        circle_fill(b, g.cx, g.cy, 2.6f * u, limiter_lit ? kRed : kAccent, 12);
        // RPM inside the lower dial.
        {
            char* p = append_fixed0(buf, sizeof(buf), std::max(s.rpm, 0.0));
            const std::string_view rpm_sv{buf, static_cast<std::size_t>(p - buf)};
            const float px = std::clamp(g.R * 0.19f, 7.0f * u, 9.0f * u);
            draw_text_centered(b, rpm_sv, g.cx, g.cy + g.R * 0.36f, px, limiter_lit ? kRed : kWhite, true);
        }
        // Gear badge.
        {
            const float gs = 20.0f * u;
            const float gx = t.x + g.left_w - 5.0f * u - gs;
            const float gy = t.y + 13.0f * u;
            const Rgba bg = limiter_lit ? kRed : kAccent;
            b.cut_rect(gx, gy, gs, gs, 2.6f * u, bg);
            std::string_view gear_sv;
            if (s.gear < 0) {
                gear_sv = "R";
            } else if (s.gear <= 9) {
                buf[0] = static_cast<char>('0' + s.gear);
                gear_sv = {buf, 1};
            } else {
                char* p = append_ull(buf, static_cast<unsigned long long>(s.gear));
                gear_sv = {buf, static_cast<std::size_t>(p - buf)};
            }
            const float gpx = 14.0f * u;
            const float gw = HudBatch::text_width(gear_sv, gpx);
            b.text(gear_sv, gx + std::floor(0.5f * (gs - gw)), gy + 2.2f * u, gpx, kInk, false);
        }
        // Speed digits.
        {
            char* p = append_fixed0(buf, sizeof(buf), std::max(s.speed_kmh, 0.0));
            const std::string_view spd_sv{buf, static_cast<std::size_t>(p - buf)};
            const float gs = 20.0f * u;
            const float avail = std::max(8.0f * u, g.left_w - 10.0f * u - gs - 2.0f * u);
            const float px = fit_text_px(spd_sv, 20.0f * u, avail, 9.0f * u);
            b.text(spd_sv, lx, t.y + 13.0f * u, px, kWhite, true);
        }
        // Boost bar fill.
        {
            const float bar_y = t.y + t.h - 11.0f * u;
            const float bar_w = g.left_w - 10.0f * u;
            const float fill = static_cast<float>(std::clamp(s.boost, 0.0, 1.0));
            b.rect(lx, bar_y, bar_w * fill, 3.0f * u, fill > 0.80f ? kAmber : kCyan);
        }
    }

    // ---- dynamic 5: centre banner -----------------------------------------------------------------
    if (L.banner.visible()) {
        const HudRect& r = L.banner;
        const float cut = 5.0f * u;
        b.cut_rect_material(r.x, r.y, r.w, r.h, cut, kPlate, 56.0f * u);
        const float line = std::max(1.0f, std::floor(0.5f * u));
        b.rect(r.x + cut, r.y, std::max(0.0f, r.w - 2.0f * cut), line, kHair);
        b.rect(r.x, r.y + cut, 3.0f * u, std::max(0.0f, r.h - 2.0f * cut), L.banner_colour);
        const float sc = L.banner_scale;
        const float tw = HudBatch::text_width(L.banner_title, sc);
        b.text(L.banner_title, std::floor(r.x + 0.5f * (r.w - tw)), r.y + 2.5f * u, sc,
               L.banner_colour, true);
        if (!L.banner_line.empty()) {
            const float lpx = L.banner_line_scale;
            const float lw = HudBatch::text_width(L.banner_line, lpx, 0.35f * u);
            b.text(L.banner_line, std::floor(r.x + 0.5f * (r.w - lw)), r.y + sc * 0.92f + 4.0f * u,
                   lpx, kWhite, true, 0.35f * u);
        }
    }

    // ---- dynamic 6: telemetry values (appended after base dynamic for stable caching) ------------
    if (L.telemetry.visible()) {
        const TelemetryGeom tg = telemetry_geom(L);
        const float r_x0 = tg.x0;
        for (std::size_t i = 0; i < s.wheels.size(); ++i) {
            const HudWheel& wh = s.wheels[i];
            const float y = tg.rows_y + static_cast<float>(i) * 11.2f * u;
            {
                char* p = append_fixed1(buf, sizeof(buf), std::clamp(wh.load_n / 1000.0, 0.0, 99.9));
                b.text({buf, static_cast<std::size_t>(p - buf)}, tg.load_x, y, 7.0f * u, kWhite, false);
            }
            const float use = static_cast<float>(std::clamp(wh.utilization, 0.0, 1.0));
            const Rgba bc = wh.combined_slip > 1.0 ? kRed : (use > 0.85f ? kAmber : kCyan);
            b.rect(tg.bar_x, y + 2.0f * u, tg.bar_w * use, 5.5f * u, bc);
            {
                const double deg = std::min(std::abs(wh.slip_angle) * 57.29577951308232, 99.0);
                char* p = append_fixed0(buf, sizeof(buf), deg);
                const std::string_view sl{buf, static_cast<std::size_t>(p - buf)};
                draw_text_right(b, sl, tg.slip_x, y, 7.0f * u,
                                wh.combined_slip > 1.0 ? kRed : kWhite, false);
            }
        }
        const float fy = tg.footer_y;
        {
            char* p = append_sv(buf, "LSD ");
            p = append_fixed0(p, static_cast<std::size_t>(buf + sizeof(buf) - p), std::abs(s.diff_lock_nm));
            p = append_sv(p, " NM");
            b.text({buf, static_cast<std::size_t>(p - buf)}, r_x0, fy, 6.5f * u, kWhite, false);
        }
        const double steer_deg = s.steer_angle * 57.29577951308232;
        const bool counter = s.steer_angle * s.yaw_rate * s.forward_speed < 0.0 &&
                             std::abs(steer_deg) > 1.0 && std::abs(s.yaw_rate) > 0.05 &&
                             std::abs(s.forward_speed) > 1.0;
        {
            char* p = append_sv(buf, counter ? "COUNTER " : "STEER ");
            p = append_fixed0(p, static_cast<std::size_t>(buf + sizeof(buf) - p),
                              std::min(std::abs(steer_deg), 99.0));
            if (steer_deg > 0.5) *p++ = 'L';
            else if (steer_deg < -0.5) *p++ = 'R';
            b.text({buf, static_cast<std::size_t>(p - buf)}, r_x0, fy + 9.0f * u, 6.5f * u,
                   counter ? kAmber : kWhite, false);
        }
    }

    // ---- dynamic 7: pause card (modal) ------------------------------------------------------------
    if (L.pause.visible()) {
        b.rect(0, 0, W, H, {0.012f, 0.016f, 0.014f, 0.58f});
        const HudRect& r = L.pause;
        const float cut = 8.0f * u;
        b.cut_rect_material(r.x, r.y, r.w, r.h, cut, kPlate, 56.0f * u);
        const float line = std::max(1.0f, std::floor(0.5f * u));
        b.rect(r.x + cut, r.y, std::max(0.0f, r.w - 2.0f * cut), line, kHair);
        b.rect(r.x, r.y + cut, 3.0f * u, std::max(0.0f, r.h - 2.0f * cut), kAccent);
        const float split = r.x + 0.57f * r.w;
        b.rect(split, r.y + 9.0f * u, line, r.h - 18.0f * u, kHair);
        const float x0 = r.x + 11.0f * u;
        const float y0 = r.y + 9.0f * u;
        const float title_px = std::min(28.0f * u, r.w * 0.085f);
        b.text("PAUSED", x0, y0, title_px, kWhite, true, 0.4f * u);
        const float jp_y = y0 + title_px * 1.02f;
        b.text("一時停止", x0, jp_y, 8.5f * u, kSand, false, 0.9f * u, hud_atlas::Face::Serif);
        const float rule_y = jp_y + 11.0f * u;
        b.rect(x0, rule_y, split - x0 - 12.0f * u, line, kHair);
        const float list_y = rule_y + 5.5f * u;
        const float row_h = std::min(10.0f * u, (r.y + r.h - 8.0f * u - list_y) / 6.0f);
        struct PauseRow { const char* key; const char* label; };
        const PauseRow rows[6]{{"P / ESC", "RESUME"}, {"R", "RESET RUN"}, {"H", "HIDE / SHOW CONTROLS"},
                               {"G", "TELEMETRY"}, {"N", "NEXT COURSE"}, {"CMD+Q", "QUIT"}};
        const float key_px = 6.0f * u;
        const float label_px = 6.8f * u;
        for (int i = 0; i < 6; ++i) {
            const float y = list_y + static_cast<float>(i) * row_h;
            const float kw = HudBatch::text_width(rows[i].key, key_px, 0.3f * u, hud_atlas::Face::Mono);
            b.cut_rect(x0, y - 0.5f * u, kw + 5.0f * u, row_h - 1.2f * u, 1.4f * u, kTrack);
            b.text(rows[i].key, x0 + 2.5f * u, y + 0.4f * u, key_px, kWhite, false, 0.3f * u,
                   hud_atlas::Face::Mono);
            b.text(rows[i].label, x0 + 56.0f * u, y, label_px, kDim, false, 0.2f * u);
        }
        const float rx = split + 9.0f * u;
        const float rx1 = r.x + r.w - 11.0f * u;
        b.text("SESSION", rx, y0, 5.8f * u, kDim, false, 0.55f * u, hud_atlas::Face::Mono);
        b.text(s.level_name != nullptr ? s.level_name : "", rx, y0 + 9.0f * u, 11.0f * u, kWhite, true);
        const std::string_view jp = japanese_course(safe_sv(s.level_name));
        if (!jp.empty()) {
            b.text(jp, rx, y0 + 21.0f * u, 6.4f * u, kSand, false, 0.5f * u, hud_atlas::Face::Serif);
        }
        const float val_y = y0 + 33.0f * u;
        b.text("TOTAL", rx, val_y, 5.4f * u, kDim, false, 0.45f * u, hud_atlas::Face::Mono);
        char* p = append_with_commas(buf, s.total);
        b.text({buf, static_cast<std::size_t>(p - buf)}, rx, val_y + 7.0f * u, 11.0f * u, kWhite, true);
        b.text("BEST", rx, val_y + 23.0f * u, 5.4f * u, kDim, false, 0.45f * u, hud_atlas::Face::Mono);
        p = append_with_commas(buf, s.best);
        draw_text_right(b, {buf, static_cast<std::size_t>(p - buf)}, rx1, val_y + 23.0f * u, 9.5f * u,
                        kAccent, true);
        const float info_y = val_y + 40.0f * u;
        const float info_px = 5.8f * u;
        const float info_step = 8.5f * u;
        float y = info_y;
        if (const auto paint = safe_sv(s.paint_name); !paint.empty()) {
            b.text(paint, rx, y, info_px, kDim, false, 0.25f * u);
            y += info_step;
        }
        if (const auto diff = safe_sv(s.diff_name); !diff.empty()) {
            b.text(diff, rx, y, info_px, kDim, false, 0.25f * u);
            y += info_step;
        }
        if (const auto map = safe_sv(s.engine_map_name); !map.empty()) {
            b.text(map, rx, y, info_px, kDim, false, 0.25f * u);
            y += info_step;
        }
        if (y + info_px <= r.y + r.h - 5.0f * u) {
            b.text(safe_sv(s.camera_name), rx, y, info_px, kDim, false, 0.25f * u);
        }
    }

    b.end_frame();
    return L;
}

HudLayout build_hud(HudBatch& b, const HudState& s, std::uint32_t w, std::uint32_t h) {
    return build_hud_cached(b, s, w, h);
}

}  // namespace gfx
