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

// Sign paint, instrument faces and the printed parking slip. Colours are sRGB.
using hud_atlas::Face;
constexpr Rgba kWhite{0.98f, 0.97f, 0.92f, 1.0f};
constexpr Rgba kInk{0.078f, 0.086f, 0.09f, 1.0f};
constexpr Rgba kYellow{1.0f, 0.78f, 0.12f, 1.0f};
constexpr Rgba kPaper{0.99f, 0.96f, 0.86f, 1.0f};
constexpr Rgba kAmber{1.0f, 0.70f, 0.12f, 1.0f};
constexpr Rgba kRed{1.0f, 0.18f, 0.12f, 1.0f};
constexpr Rgba kCyan{0.42f, 0.84f, 0.77f, 1.0f};
constexpr Rgba kGreen{0.42f, 0.86f, 0.46f, 1.0f};
constexpr Rgba kDim{0.74f, 0.76f, 0.75f, 1.0f};
constexpr Rgba kPlate{0.058f, 0.070f, 0.082f, 0.96f};
constexpr Rgba kSwitch{0.105f, 0.12f, 0.13f, 0.96f};
constexpr Rgba kTrack{0.25f, 0.27f, 0.28f, 1.0f};
constexpr Rgba kHair{0.39f, 0.41f, 0.41f, 1.0f};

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

// Auxiliary indications sit below the location sign. Keep their order stable as
// individual switches change, even when there's only room for a one-line sign.
struct StatusLine {
    std::string_view text;
    Rgba colour;
};

auto indicators(const HudState& s, char (&pickup_buf)[32]) {
    std::string_view pk_sv{};
    Rgba pk_col = kYellow;
    if (s.pickups_total > 0) {
        if (s.gate_open) {
            pk_sv = "GATE OPEN";
            pk_col = kGreen;
        } else {
            char* p = append_sv(pickup_buf, "PICKUPS ");
            p = append_ull(p, static_cast<unsigned long long>(std::max(0, s.pickups_collected)));
            *p++ = '/';
            p = append_ull(p, static_cast<unsigned long long>(s.pickups_total));
            pk_sv = {pickup_buf, static_cast<std::size_t>(p - pickup_buf)};
            pk_col = kYellow;
        }
    }
    return std::array<StatusLine, 5>{{
        {pk_sv, pk_col},
        {s.on_ramp ? "ON RAMP" : "", kYellow},
        {s.assist ? "ASSIST ON" : "", kCyan},
        {s.controller ? "GAMEPAD" : "", kDim},
        {!s.audio_available ? "AUDIO OFF" : (s.muted ? "MUTED" : ""), kRed},
    }};
}

const char* button_label(HudButton b, const HudState& s) {
    switch (b) {
        case HudButton::Mute: return s.muted ? "Unmute" : "Mute";
        case HudButton::Reset: return "Reset";
        case HudButton::Pause: return s.paused ? "Resume" : "Pause";
        case HudButton::Camera: return "Camera";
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
constexpr float kDialRadius = 47.0f;
constexpr float kStart = 140.0f * kPi / 180.0f;
constexpr float kSweep = 260.0f * kPi / 180.0f;

struct Dial {
    float x, y, radius;
};

Dial dial(const HudLayout& l) {
    const float radius = kDialRadius * l.u;
    return {l.tach.x + l.tach.w - radius, l.tach.y + radius, radius};
}

void compute_static_layout(HudLayout& l, const HudState& s, std::uint32_t w, std::uint32_t h) {
    l = {};
    if (w == 0 || h == 0) return;
    const float W = static_cast<float>(w);
    const float H = static_cast<float>(h);
    const float u = hud_scale(w, h);
    const bool compact = W < 445.0f * u || H < 260.0f * u;
    const float m = std::round((compact ? 6.0f : 10.0f) * u);
    l.u = u;
    l.m = m;

    const float width = (compact ? 128.0f : 152.0f) * u;
    l.score = {m, m, width, 60.0f * u};
    l.slip = {m + 6.0f * u, m + 48.0f * u, width - 49.0f * u, 4.0f * u};
    const float gap = 1.5f * u;
    const float bw = (width - 3.0f * gap) * 0.25f;
    const float by = m + l.score.h + gap;
    for (std::size_t i = 0; i < l.buttons.size(); ++i) {
        l.buttons[i] = {m + static_cast<float>(i) * (bw + gap), by, bw, 17.0f * u};
    }

    const bool course = !safe_sv(s.level_name).empty();
    l.status_compact = compact;
    const float sw = (compact ? (course ? 130.0f : 85.0f) : 146.0f) * u;
    float sh = (compact ? 18.0f : (course ? 53.0f : 22.0f)) * u;
    char pk_buf[32];
    for (const auto& line : indicators(s, pk_buf)) {
        if (!line.text.empty()) sh += 11.0f * u;
    }
    l.status = {W - m - sw, m, sw, sh};

    const float tw = 176.0f * u;
    const float th = 2.0f * kDialRadius * u;
    l.tach = {W - m - tw, H - m - th, tw, th};
    l.chassis = {l.tach.x, l.tach.y + 64.0f * u, 81.0f * u, 24.0f * u};

    const float top = by + 21.0f * u;
    const HudRect table{m, top, width, 93.0f * u};
    // On short windows give an explicit request for controls priority over telemetry.
    const float controls_h = 89.0f * u;
    const float reserve = s.show_help ? controls_h + 3 * u : 0;
    if (s.show_telemetry && table.y + table.h + reserve <= H - m && !table.overlaps(l.tach)) {
        l.telemetry = table;
    }

    // The driving key strip fits beside the dial. H opens the full reference.
    const float available = l.tach.x - m - 5.0f * u;
    const float bottom = l.telemetry.visible() ? table.y + table.h : top;
    const bool expanded = s.show_help && H - m - bottom >= controls_h;
    const float help_w = std::min(available, (expanded ? 255.0f : 217.0f) * u);
    const float help_h = expanded ? controls_h : 18.0f * u;
    if (help_w >= 90.0f * u && H - m - help_h >= bottom && (!s.show_help || expanded)) {
        l.help = {m, H - m - help_h, help_w, help_h};
    }

    if (s.paused) {
        const float pw = std::min(W - 2.0f * m, 334.0f * u);
        const float ph = std::min(H - 2.0f * m, 168.0f * u);
        l.pause = {std::floor((W - pw) * 0.5f), std::floor((H - ph) * 0.5f), pw, ph};
    }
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
    } else if (s.early_ramp_age < 1.8) {
        title_sv = "EARLY RAMP -50%";
        line_sv = "CLEAR PICKUPS FIRST";
        colour = kRed;
    } else if (s.gate_banked > 0.0 && s.gate_banked_age < 2.2) {
        title_sv = "GATE BANKED!";
        char* p = line_buf;
        *p++ = '+';
        p = append_with_commas(p, s.gate_banked);
        p = append_sv(p, " BANKED");
        line_sv = {line_buf, static_cast<std::size_t>(p - line_buf)};
        colour = kGreen;
    } else if (s.gate_open && s.pickup_age < 2.0) {
        title_sv = "GATE OPEN!";
        line_sv = "HIT RAMP TO BANK";
        colour = kGreen;
    } else if (s.drifting) {
        title_sv = s.zigzagging
                       ? "ZIG-ZAG!"
                       : (s.circling ? "CIRCLING!"
                                     : (s.pickup_age < 1.0 && s.pickup_pts > 0.0
                                            ? "PICKUP!"
                                            : (s.near_pillar ? "PILLAR CLIP!"
                                                             : (s.scraping ? "SCRAPING" : "DRIFT!"))));
        colour = (s.zigzagging || s.circling)
                     ? kRed
                     : ((s.pickup_age < 1.0 && s.pickup_pts > 0.0)
                            ? kYellow
                            : (s.near_pillar ? kCyan : (s.scraping ? kRed : kAmber)));
    } else if (s.combo > 0.0) {
        title_sv = (s.pickup_age < 1.0 && s.pickup_pts > 0.0) ? "PICKUP!" : "LINK IT";
        colour = (s.pickup_age < 1.0 && s.pickup_pts > 0.0) ? kYellow : kDim;
    } else if (s.banked > 0.0 && s.banked_age < 1.6) {
        char* p = title_buf;
        *p++ = '+';
        p = append_with_commas(p, s.banked);
        title_sv = {title_buf, static_cast<std::size_t>(p - title_buf)};
        colour = kYellow;
        line_sv = "BANKED";
    }
    const bool special_gate_banner =
        (s.early_ramp_age < 1.8) || (s.gate_banked > 0.0 && s.gate_banked_age < 2.2) ||
        (s.gate_open && s.pickup_age < 2.0);
    if (s.impact_flash <= 0.5 && !special_gate_banner && s.combo > 0.0) {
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

    // At small widths the detail line yields to the headline. The live score and
    // multiplier remain available at the left even when only the headline fits.
    const float room = gap_r - gap_l;
    if (room < 52.0f * u) return;
    const float title_width = text_width_impl(title_sv, 1, 0, Face::Display);
    const float sc = std::min(20.0f * u, (room - 16.0f * u) / title_width);
    if (sc < 9.0f * u) return;
    const float line_width = text_width_impl(line_sv, 1, 0, Face::Display);
    const float detail = line_sv.empty() ? 0.0f : std::min(9.0f * u, (room - 12.0f * u) / line_width);
    L.banner_scale = sc;
    L.banner_line_scale = detail >= 7.0f * u ? detail : 0.0f;
    const float bw = std::max(sc * title_width + 16.0f * u, line_width * L.banner_line_scale + 12.0f * u);
    const float bh = sc + 5.0f * u + (L.banner_line_scale > 0 ? 15.0f * u : 0.0f);
    const float x = std::clamp((W - bw) * 0.5f, gap_l, std::max(gap_l, gap_r - bw));
    L.banner = {x, m + 0.04f * H, bw, bh};
}

void arc_band(HudBatch& b, float cx, float cy, float ri, float ro, float a0, float a1, int segments, Rgba c) {
    if (segments <= 0 || ro <= ri) return;
    for (int i = 0; i < segments; ++i) {
        const float t0 = static_cast<float>(i) / static_cast<float>(segments);
        const float t1 = static_cast<float>(i + 1) / static_cast<float>(segments);
        const float b0 = a0 + (a1 - a0) * t0;
        const float b1 = a0 + (a1 - a0) * t1;
        const float c0 = std::cos(b0), s0 = std::sin(b0);
        const float c1 = std::cos(b1), s1 = std::sin(b1);
        b.quad(cx + c0 * ri, cy + s0 * ri, cx + c0 * ro, cy + s0 * ro, cx + c1 * ro, cy + s1 * ro, cx + c1 * ri,
               cy + s1 * ri, c);
    }
}

void circle_fill(HudBatch& b, float cx, float cy, float r, Rgba c, int segments = 16) {
    if (r <= 0.0f) return;
    for (int i = 0; i < segments; ++i) {
        const float a0 = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(segments);
        const float a1 = 2.0f * kPi * static_cast<float>(i + 1) / static_cast<float>(segments);
        b.triangle(cx, cy, cx + std::cos(a0) * r, cy + std::sin(a0) * r, cx + std::cos(a1) * r,
                   cy + std::sin(a1) * r, c);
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

float fit_text_px(std::string_view s, float max_px, float max_width, float min_px, float tracking = 0.0f,
                  hud_atlas::Face face = hud_atlas::Face::Display) {
    float px = max_px;
    while (px > min_px && HudBatch::text_width(s, px, tracking, face) > max_width) {
        px -= 0.25f;
    }
    return px;
}

// Align labels by the centre of their capitals. The three fonts have very
// different ascents, especially when mixing kana with Latin on one sign.
float label_y(float cy, float px, Face face = Face::Display) {
    const float half_cap = face == Face::Serif ? 0.4f : (face == Face::Mono ? 0.33f : 0.36f);
    return cy - (hud_atlas::kAscent[static_cast<std::size_t>(face)] - half_cap) * px;
}

void centred(HudBatch& b, std::string_view text, float x, float y, float px, Rgba c, Face face = Face::Display,
             float track = 0.0f) {
    draw_text_centered(b, text, x, label_y(y, px, face), px, c, false, track, face);
}

void right_label(HudBatch& b, std::string_view text, float x, float y, float px, Rgba c) {
    draw_text_right(b, text, x, label_y(y, px), px, c, false);
}

void plate(HudBatch& b, const HudRect& r, float u) {
    b.rect_material(r.x, r.y, r.w, r.h, kPlate, 56.0f * u);
}

void draw_help(HudBatch& b, const HudLayout& l, const HudState& s) {
    const HudRect& r = l.help;
    if (!r.visible()) return;
    const float u = l.u;
    plate(b, r, u);
    const float x = r.x + 5.0f * u;
    const float y = r.y + 9.0f * u;
    const float right = r.x + r.w - 5.0f * u;
    auto key = [&](std::string_view name, std::string_view action, float left, float cy) {
        const float kw = HudBatch::text_width(name, 7.7f * u) + 5.0f * u;
        b.rect(left, cy - 5.0f * u, kw, 10.0f * u, kWhite);
        centred(b, name, left + 0.5f * kw, cy, 7.7f * u, kInk);
        b.text(action, left + kw + 3.0f * u, label_y(cy, 7.6f * u), 7.6f * u, kWhite, false);
    };
    if (s.show_help && r.w < 224 * u) {
        const char* rows[] = {"W S   Drive / brake", "A D   Steer",       "Space   Handbrake",
                              "Shift   Clutch kick", "Q E   Shift gears", "G   Telemetry",
                              "N   Next floor",      "C   Camera",        "P   Pause",
                              "H   Close controls"};
        float cy = r.y + 7 * u;
        for (const auto* row : rows) {
            b.text(row, x, label_y(cy, 8 * u), 8 * u, kWhite, false);
            cy += 8.3f * u;
        }
        return;
    }
    if (!s.show_help) {
        if (r.w >= 215.0f * u) {
            key("W S", "Drive", x, y);
            key("A D", "Steer", x + 43.0f * u, y);
            key("SPACE", "Handbrake", x + 86.0f * u, y);
        } else if (r.w >= 130.0f * u) {
            key("W A S D", "Drive", x, y);
        }
        key("H", "Controls", right - 43.0f * u, y);
        return;
    }
    b.text("CONTROLS", x, label_y(y, 9.0f * u), 9.0f * u, kYellow, false, 0.4f * u);
    right_label(b, "H   Close", right, y, 8.0f * u, kDim);
    b.rect(x, y + 7.0f * u, right - x, 0.6f * u, kTrack);
    struct Binding {
        const char* name;
        const char* action;
    };
    constexpr Binding keys[]{{"W S", "Drive / brake"}, {"A D", "Steer"},       {"Q E", "Shift"},
                             {"T", "Auto / manual"},   {"SPACE", "Handbrake"}, {"SHIFT", "Clutch kick"},
                             {"G", "Telemetry"},       {"N", "Next floor"},    {"K", "Paint"},
                             {"L", "Lights"},          {"X", "Assist"},        {"F", "Fullscreen"}};
    const float size = (r.w - 10 * u) / 245.0f;
    for (std::size_t i = 0; i < std::size(keys); ++i) {
        const float left = x + static_cast<float>(i / 4) * 81.0f * size;
        key(keys[i].name, keys[i].action, left, y + (14.0f + static_cast<float>(i % 4) * 12.0f) * u);
    }
    const auto hint = [&](std::string_view line, float dy) {
        const float px = fit_text_px(line, 7.5f * u, right - x, 6.0f * u);
        b.text(line, x, label_y(y + dy * u, px), px, kDim, false);
    };
    hint("V  Diff     B  Map     , .  Look     - =  Zoom     0  Reset zoom", 60);
    hint("C  Camera     M  Mute     R  Reset run     P / Esc  Pause", 72);
}

void draw_switches(HudBatch& b, const HudLayout& l, const HudState& s) {
    const float u = l.u;
    for (std::size_t i = 0; i < l.buttons.size(); ++i) {
        const auto id = static_cast<HudButton>(i);
        const auto& r = l.buttons[i];
        const bool active = (s.muted && id == HudButton::Mute) || (s.paused && id == HudButton::Pause);
        const bool hover = !s.paused && s.hovered == id;
        const Rgba fg = hover ? kInk : (active ? kYellow : kWhite);
        b.rect(r.x, r.y, r.w, r.h, hover ? kYellow : kSwitch);
        const float cy = r.y + 0.5f * r.h;
        const float cx = r.x + 0.5f * r.w;
        const std::string_view label = button_label(id, s);
        const float icon = 10.0f * u;
        const float prefix = l.status_compact ? 0 : icon + u;
        const float px = fit_text_px(label, 7.6f * u, r.w - prefix - 3 * u, 6.5f * u);
        if (prefix > 0) {
            const float lw = HudBatch::text_width(label, px);
            b.icon(button_icon(id, s), cx - (lw + prefix) * 0.5f, cy - icon * 0.5f, icon, fg);
        }
        centred(b, label, cx + prefix * 0.5f, cy, px, fg);
    }
}

void draw_location(HudBatch& b, const HudLayout& l, const HudState& s) {
    const HudRect& r = l.status;
    const float u = l.u;
    const float right = r.x + r.w;
    const auto course = safe_sv(s.level_name);
    const auto camera = safe_sv(s.camera_name);
    const auto code = safe_sv(s.floor_code);
    float y = r.y;
    if (l.status_compact) {
        const std::string line =
            course.empty() ? std::string(camera) : std::string(course) + "  /  " + std::string(camera);
        const float badge = code.empty() ? 0 : 24 * u;
        b.rect(r.x, y, r.w, 18.0f * u, kPlate);
        const float px = fit_text_px(line, 10.0f * u, r.w - badge - 8.0f * u, 6.0f * u);
        centred(b, line, r.x + (r.w - badge) * 0.5f, y + 9.0f * u, px, kWhite);
        if (!code.empty()) {
            b.rect(right - badge, y, badge, 18 * u, kYellow);
            centred(b, code, right - badge * 0.5f, y + 9 * u, 10 * u, kInk);
        }
        y += 18.0f * u;
    } else {
        if (!course.empty()) {
            const float edge = right - 37.0f * u;
            b.rect(r.x, y, r.w, 31.0f * u, kPlate);
            b.rect(edge, y, 37.0f * u, 31.0f * u, kYellow);
            centred(b, code.empty() ? "FD3S" : code, edge + 18.5f * u, y + 14.0f * u,
                    (code.empty() ? 13.0f : 17.0f) * u, kInk);
            // Same hazard paint as the columns on B2.
            for (int i = 0; i < 6; ++i) {
                const float x = edge + static_cast<float>(i) * 6.0f * u;
                const float bottom = y + 31.0f * u;
                b.quad(x, bottom, x + 3 * u, bottom - 4 * u, x + 6 * u, bottom - 4 * u, x + 3 * u, bottom,
                       kInk);
            }
            constexpr std::string_view floors[]{"B2F", "B1F", "1F", "2F", "3F", "4F", "RF"};
            for (std::size_t i = 0; i < std::size(floors); ++i) {
                const bool here = code == floors[i];
                b.rect(r.x + 5 * u, y + (25.0f - 3.5f * static_cast<float>(i)) * u, (here ? 9.0f : 5.0f) * u,
                       2 * u, here ? kYellow : kTrack);
            }
            const float title_px = fit_text_px(course, 13 * u, edge - r.x - 23 * u, 8 * u);
            right_label(b, course, edge - 6.0f * u, y + 10.0f * u, title_px, kWhite);
            draw_text_right(b, japanese_course(course), edge - 6.0f * u,
                            label_y(y + 23 * u, 8 * u, Face::Serif), 8 * u, kYellow, false, 0.8f * u,
                            Face::Serif);
            y += 31.0f * u;
        }
        b.rect(r.x, y, r.w, 22 * u, kSwitch);
        const float left = r.x + 5 * u;
        const float px = 7.5f * u;
        b.text(camera, left, label_y(y + 6 * u, px), px, kWhite, false);
        right_label(b, safe_sv(s.paint_name), right - 5 * u, y + 6 * u, px, kDim);
        b.text(safe_sv(s.diff_name), left, label_y(y + 16 * u, px), px, kDim, false);
        right_label(b, safe_sv(s.engine_map_name), right - 5 * u, y + 16 * u, px, kDim);
        y += 22.0f * u;
    }
    char pk_buf[32];
    for (const auto& line : indicators(s, pk_buf)) {
        if (line.text.empty()) continue;
        const float width = HudBatch::text_width(line.text, 8 * u) + 10 * u;
        b.rect(right - width, y, width, 11 * u, kPlate);
        right_label(b, line.text, right - 5 * u, y + 5.5f * u, 8 * u, line.colour);
        y += 11 * u;
    }
}

void draw_score_face(HudBatch& b, const HudLayout& l) {
    const HudRect& r = l.score;
    const float u = l.u;
    const float x = r.x + 6 * u;
    plate(b, r, u);
    b.text("DRIFT SCORE", x, label_y(r.y + 8 * u, 7.6f * u), 7.6f * u, kYellow, false, 0.6f * u);
    const float split = r.x + 0.54f * r.w;
    b.rect(split, r.y + 15 * u, 0.6f * u, 22 * u, kTrack);
    b.text("TOTAL", split + 5 * u, label_y(r.y + 20 * u, 7 * u), 7 * u, kDim, false);
    b.text("BEST", split + 5 * u, label_y(r.y + 32 * u, 7 * u), 7 * u, kDim, false);
    const auto& g = l.slip;
    b.rect(g.x, g.y, g.w, g.h, kTrack);
    for (int i = 0; i <= 12; ++i) {
        const float tx = g.x + g.w * static_cast<float>(i) / 12.0f;
        const float len = (i % 3 == 0 ? 3.0f : 1.5f) * u;
        b.rect(tx - 0.3f * u, g.y - len - u, std::max(1.0f, 0.6f * u), len, i % 3 == 0 ? kDim : kHair);
    }
    b.rect(g.x + std::floor(g.w * 0.5f), g.y - 5 * u, u, g.h + 7 * u, kWhite);
    right_label(b, "SLIP", r.x + r.w - 6 * u, r.y + 43 * u, 6.8f * u, kDim);
}

void draw_score(HudBatch& b, const HudLayout& l, const HudState& s) {
    const auto& r = l.score;
    const float u = l.u;
    const float x = r.x + 6 * u;
    const float right = r.x + r.w - 6 * u;
    const float split = r.x + r.w * 0.54f;
    char buf[64];
    auto points = [&](double n) {
        const char* end = append_with_commas(buf, n);
        return std::string_view(buf, static_cast<std::size_t>(end - buf));
    };
    const auto combo = points(s.combo);
    const float size = fit_text_px(combo, 30 * u, split - x - 4 * u, 7 * u);
    b.text(combo, x, label_y(r.y + 26 * u, size), size, kWhite, false);
    const float avail = right - split - 27 * u;
    const auto total = points(s.total);
    right_label(b, total, right, r.y + 20 * u, fit_text_px(total, 10 * u, avail, 5 * u), kWhite);
    const auto best = points(s.best);
    right_label(b, best, right, r.y + 32 * u, fit_text_px(best, 10 * u, avail, 5 * u), kWhite);
    char* p = append_sv(buf, "×");
    p = append_fixed1(p, 32, std::isfinite(s.multiplier) ? std::max(s.multiplier, 0.0) : 1.0);
    right_label(b, {buf, static_cast<std::size_t>(p - buf)}, right, r.y + 8 * u, 10 * u,
                s.multiplier > 1 ? kAmber : kDim);

    const double slip = std::isfinite(s.slip_deg) ? s.slip_deg : 0.0;
    p = append_fixed0(buf, sizeof(buf), std::min(std::abs(slip), 179.0));
    p = append_sv(p, "°");
    if (std::abs(slip) > 0.5) p = append_sv(p, slip > 0 ? " L" : " R");
    right_label(b, {buf, static_cast<std::size_t>(p - buf)}, right, r.y + 52 * u, 9 * u, kWhite);
    const HudRect& g = l.slip;
    const float mid = g.x + std::floor(g.w * 0.5f);
    const float len = static_cast<float>(std::min(std::abs(slip) / 90.0, 1.0)) * g.w * 0.5f;
    b.rect(slip > 0 ? mid - len : mid, g.y, len, g.h, s.drifting ? kAmber : kWhite);
}

void draw_instruments(HudBatch& b, const HudLayout& l, const HudState& s) {
    const float u = l.u;
    const auto& t = l.tach;
    const float x = t.x, y = t.y;
    const auto g = dial(l);
    // The digital display tucks under the bezel. No empty strip above the dial.
    b.rect_material(x, y + 7 * u, g.x - x, 81 * u, kPlate, 56 * u);
    b.rect(x + 6 * u, y + 49 * u, 69 * u, 0.6f * u, kTrack);
    b.text("km/h", x + 6 * u, label_y(y + 42 * u, 8 * u), 8 * u, kWhite, false);
    const auto mode = s.handbrake ? "HANDBRAKE" : (s.manual ? "MANUAL" : "AUTO");
    right_label(b, mode, x + 75 * u, y + 42 * u, 7.5f * u, s.handbrake ? kRed : kDim);
    b.text("BOOST", x + 6 * u, label_y(y + 56 * u, 7 * u), 7 * u, kDim, false);
    b.rect(x + 30 * u, y + 54 * u, 45 * u, 4 * u, kTrack);

    const auto& c = l.chassis;
    const float cy = c.y + c.h * 0.5f;
    b.text("LOAD", x + 6 * u, label_y(cy, 7 * u), 7 * u, kDim, false);
    b.rect(x + 31 * u, cy - 8 * u, 7 * u, 16 * u, kHair);
    b.rect(x + 32 * u, cy - 4 * u, 5 * u, 8 * u, kInk);
    b.rect(x + 49 * u, cy - 9 * u, 0.5f * u, 18 * u, kTrack);
    centred(b, "G", x + 56 * u, cy, 7 * u, kDim);
    const float gx = x + 69 * u;
    arc_band(b, gx, cy, 8.5f * u, 9 * u, 0, 2 * kPi, 32, kDim);
    b.rect(gx - 9 * u, cy - 0.25f * u, 18 * u, 0.5f * u, kHair);
    b.rect(gx - 0.25f * u, cy - 9 * u, 0.5f * u, 18 * u, kHair);

    // Black rubber rim, brushed metal lip, scale and the painted red sector.
    const float R = g.radius;
    circle_fill(b, g.x, g.y, R, kInk, 96);
    arc_band(b, g.x, g.y, R - 2.4f * u, R - u, 0, 2 * kPi, 96, kHair);
    arc_band(b, g.x, g.y, R - 1.6f * u, R - u, 1.05f * kPi, 1.78f * kPi, 40, kDim);
    circle_fill(b, g.x, g.y, R - 4 * u, {0.036f, 0.04f, 0.043f, 1}, 96);
    const float red = static_cast<float>(std::clamp(s.redline / std::max(1.0, s.rpm_max), 0.0, 1.0));
    arc_band(b, g.x, g.y, R - 12 * u, R - 5 * u, kStart + kSweep * red, kStart + kSweep, 24, kRed);
    for (int i = 0; i <= 36; ++i) {
        const float f = static_cast<float>(i) / 36;
        const float a = kStart + kSweep * f;
        const float dx = std::cos(a), dy = std::sin(a);
        const bool major = i % 4 == 0;
        const float ri = R - (major ? 12.0f : 8.5f) * u;
        const float ro = R - 5 * u;
        b.line(g.x + dx * ri, g.y + dy * ri, g.x + dx * ro, g.y + dy * ro, (major ? 1.5f : 0.65f) * u,
               major ? kWhite : kDim);
        if (major) {
            const char digit = static_cast<char>('0' + i / 4);
            centred(b, {&digit, 1}, g.x + dx * 28 * u, g.y + dy * 28 * u, 10.5f * u, f >= red ? kRed : kWhite);
        }
    }
    centred(b, "×1000", g.x, g.y - 13 * u, 7 * u, kDim);
    b.rect(g.x - 12 * u, g.y + 13 * u, 24 * u, 11 * u, kSwitch);
    centred(b, "RPM", g.x, g.y + 30 * u, 7 * u, kDim, Face::Display, 0.5f * u);
}

// Three fixed places on a slanted seven-segment display. Keeping the units
// digit still avoids a visible jump when accelerating through 9 or 99 km/h.
void draw_speed(HudBatch& b, float x, float y, float u, double speed) {
    constexpr unsigned segments[]{0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f};
    int value = static_cast<int>(std::round(std::clamp(std::isfinite(speed) ? speed : 0.0, 0.0, 999.0)));
    for (int place = 2; place >= 0; --place) {
        const unsigned bits = (place == 2 || value > 0) ? segments[value % 10] : 0u;
        value /= 10;
        const float start = x + static_cast<float>(place) * 15 * u;
        auto segment = [&](unsigned bit, float x0, float y0, float x1, float y1) {
            const Rgba ink = (bits & bit) ? kWhite : kInk;
            const float a = start + (x0 + 0.12f * (24 - y0)) * u, c = start + (x1 + 0.12f * (24 - y1)) * u;
            b.line(a, y + y0 * u, c, y + y1 * u, 2.6f * u, ink);
        };
        segment(0x01, 1.8f, 1, 9.2f, 1);
        segment(0x02, 11, 2, 11, 11.3f);
        segment(0x04, 11, 12.7f, 11, 22);
        segment(0x08, 1.8f, 23, 9.2f, 23);
        segment(0x10, 0, 12.7f, 0, 22);
        segment(0x20, 0, 2, 0, 11.3f);
        segment(0x40, 1.8f, 12, 9.2f, 12);
    }
}

void draw_needles(HudBatch& b, const HudLayout& l, const HudState& s) {
    const float u = l.u;
    const float x = l.tach.x, y = l.tach.y;
    const bool lit = s.rpm > s.redline && std::fmod(std::max(0.0, s.time_s) * 8.0, 1.0) < 0.5;
    char buf[64];
    const auto number = [&](double value) {
        const char* end = append_fixed0(buf, sizeof(buf), std::max(0.0, value));
        return std::string_view(buf, static_cast<std::size_t>(end - buf));
    };
    draw_speed(b, x + 5 * u, y + 12 * u, u, s.speed_kmh);
    b.rect(x + 54 * u, y + 12 * u, 21 * u, 24 * u, lit ? kRed : kYellow);
    const auto gear = s.gear < 0 ? std::string_view("R") : number(s.gear);
    centred(b, gear, x + 64.5f * u, y + 24 * u, 22 * u, kInk);
    const float boost = static_cast<float>(std::clamp(s.boost, 0.0, 1.0));
    b.rect(x + 30 * u, y + 54 * u, boost * 45 * u, 4 * u, boost > 0.8f ? kAmber : kCyan);

    const float cy = l.chassis.y + l.chassis.h * 0.5f;
    for (std::size_t i = 0; i < s.wheels.size(); ++i) {
        b.rect(x + (i % 2 == 0 ? 25.0f : 39.0f) * u, cy + (i < 2 ? -8.0f : 2.0f) * u, 5 * u, 6 * u,
               load_colour(s.wheels[i].load_n, s.load_ref_n));
    }
    const double ax = std::isfinite(s.accel_lat_g) ? s.accel_lat_g : 0.0;
    const double ay = std::isfinite(s.accel_long_g) ? s.accel_long_g : 0.0;
    const double mag = std::hypot(ax, ay);
    const float dx = static_cast<float>(ax / std::max(1.2, mag));
    const float dy = static_cast<float>(ay / std::max(1.2, mag));
    circle_fill(b, x + (69 + 7 * dx) * u, cy + dy * 7 * u, 2 * u, mag > 1.02 ? kAmber : kWhite);

    const auto g = dial(l);
    const float rpm = static_cast<float>(std::clamp(s.rpm / std::max(1.0, s.rpm_max), 0.0, 1.0));
    const float a = kStart + kSweep * rpm;
    const float tx = std::cos(a) * u, ty = std::sin(a) * u;
    const Rgba needle = lit ? kWhite : kRed;
    b.quad(g.x - 9 * tx - 1.7f * ty, g.y - 9 * ty + 1.7f * tx, g.x - 9 * tx + 1.7f * ty,
           g.y - 9 * ty - 1.7f * tx, g.x + 39 * tx + 0.4f * ty, g.y + 39 * ty - 0.4f * tx,
           g.x + 39 * tx - 0.4f * ty, g.y + 39 * ty + 0.4f * tx, needle);
    circle_fill(b, g.x, g.y, 5 * u, kTrack, 24);
    circle_fill(b, g.x, g.y, 4 * u, kInk, 24);
    circle_fill(b, g.x, g.y, 1.6f * u, needle);
    centred(b, number(s.rpm), g.x, g.y + 18.5f * u, 9 * u, lit ? kRed : kWhite);
}

void draw_banner(HudBatch& b, const HudLayout& l) {
    const auto& r = l.banner;
    const float u = l.u;
    const float cx = r.x + r.w * 0.5f;
    const float bh = l.banner_scale + 5 * u;
    b.rect(r.x, r.y, r.w, bh, l.banner_colour);
    centred(b, l.banner_title, cx, r.y + 0.5f * bh, l.banner_scale, kInk);
    if (l.banner_line_scale > 0) {
        b.rect(r.x, r.y + bh, r.w, r.h - bh, kPlate);
        centred(b, l.banner_line, cx, r.y + bh + 7.5f * u, l.banner_line_scale, kWhite);
    }
}

struct TelemetryGeom {
    float left, load, bar, width, right, rows;
};

TelemetryGeom telemetry_geom(const HudLayout& l) {
    const float u = l.u;
    const auto& r = l.telemetry;
    return {r.x + 6 * u, r.x + 27 * u, r.x + 49 * u, r.w - 78 * u, r.x + r.w - 6 * u, r.y + 22 * u};
}

void draw_telemetry_face(HudBatch& b, const HudLayout& l) {
    const float u = l.u;
    const auto& r = l.telemetry;
    const auto t = telemetry_geom(l);
    plate(b, r, u);
    b.rect(r.x, r.y, r.w, 15 * u, kSwitch);
    const float py = label_y(r.y + 7.5f * u, 7.5f * u);
    b.text("TYRE", t.left, py, 7.5f * u, kDim, false);
    b.text("kN", t.load, py, 7.5f * u, kDim, false);
    b.text("GRIP", t.bar, py, 7.5f * u, kDim, false);
    right_label(b, "SLIP", t.right, r.y + 7.5f * u, 7.5f * u, kDim);
    constexpr std::string_view names[]{"FL", "FR", "RL", "RR"};
    for (std::size_t i = 0; i < std::size(names); ++i) {
        const float y = t.rows + static_cast<float>(i) * 12 * u;
        b.text(names[i], t.left, label_y(y, 8.5f * u), 8.5f * u, kWhite, false);
        b.rect(t.bar, y - 2.5f * u, t.width, 5 * u, kTrack);
    }
    b.rect(t.left, r.y + 65 * u, t.right - t.left, 0.5f * u, kHair);
}

void draw_telemetry(HudBatch& b, const HudLayout& l, const HudState& s) {
    const auto t = telemetry_geom(l);
    const float u = l.u;
    char buf[64];
    for (std::size_t i = 0; i < s.wheels.size(); ++i) {
        const auto& wheel = s.wheels[i];
        const float y = t.rows + static_cast<float>(i) * 12 * u;
        char* p = append_fixed1(buf, sizeof(buf), std::clamp(wheel.load_n / 1000.0, 0.0, 99.9));
        b.text({buf, static_cast<std::size_t>(p - buf)}, t.load, label_y(y, 8.5f * u), 8.5f * u, kWhite, false);
        const float use = static_cast<float>(std::clamp(wheel.utilization, 0.0, 1.0));
        const bool sliding = wheel.combined_slip > 1.0;
        b.rect(t.bar, y - 2.5f * u, t.width * use, 5 * u, sliding ? kRed : (use > 0.85f ? kAmber : kCyan));
        p = append_fixed0(buf, sizeof(buf), std::min(std::abs(wheel.slip_angle) * 180.0 / kPi, 99.0));
        p = append_sv(p, "°");
        right_label(b, {buf, static_cast<std::size_t>(p - buf)}, t.right, y, 8.5f * u, sliding ? kRed : kWhite);
    }
    const float cy = l.telemetry.y + 73 * u;
    char* p = append_sv(buf, "LSD ");
    p = append_fixed0(p, 32, std::abs(s.diff_lock_nm));
    p = append_sv(p, " Nm");
    b.text({buf, static_cast<std::size_t>(p - buf)}, t.left, label_y(cy, 8 * u), 8 * u, kWhite, false);
    const double deg = s.steer_angle * 180.0 / kPi;
    const bool counter = s.steer_angle * s.yaw_rate * s.forward_speed < 0.0 && std::abs(deg) > 1.0 &&
                         std::abs(s.yaw_rate) > 0.05 && std::abs(s.forward_speed) > 1.0;
    p = append_sv(buf, counter ? "COUNTER " : "STEER ");
    p = append_fixed0(p, 32, std::min(std::abs(deg), 99.0));
    if (std::abs(deg) > 0.5) *p++ = deg > 0.0 ? 'L' : 'R';
    right_label(b, {buf, static_cast<std::size_t>(p - buf)}, t.right, cy, 8 * u, counter ? kAmber : kWhite);
    b.text(format_fps_line(buf, s.fps, s.physics_hz), t.left, label_y(cy + 12 * u, 7 * u, Face::Mono), 7 * u,
           kDim, false, 0.0f, Face::Mono);
}

struct TicketAction {
    HudButton button;
    const char* key;
};
constexpr TicketAction kTicketRows[]{{HudButton::Pause, "P / ESC"}, {HudButton::Reset, "R"},
                                     {HudButton::NextFloor, "N"},   {HudButton::Controls, "H"},
                                     {HudButton::Telemetry, "G"},   {HudButton::Mute, "M"}};

float ticket_scale(const HudLayout& l) {
    return std::min({l.u, l.pause.w / 334.0f, l.pause.h / 168.0f});
}

HudRect ticket_row(const HudLayout& l, std::size_t i) {
    const float u = ticket_scale(l);
    return {l.pause.x + 12 * u, l.pause.y + (70.75f + 14.5f * static_cast<float>(i)) * u, 154 * u, 14.5f * u};
}

void draw_ticket(HudBatch& b, const HudLayout& l, const HudState& s, float W, float H) {
    const auto& r = l.pause;
    const float u = ticket_scale(l);
    const float x = r.x, y = r.y, end = r.x + r.w;
    const float split = x + 178 * u;
    const float stub = split + 12 * u, right = end - 12 * u;
    b.rect(0, 0, W, H, {0.01f, 0.014f, 0.02f, 0.86f});
    b.rect_material(x, y, r.w, r.h, kPaper, 64 * u);
    b.rect(x, y, r.w, 24 * u, kYellow);
    b.icon(hud_atlas::Icon::Flag, x + 9 * u, y + 3 * u, 18 * u, kInk);
    b.text("RX-7   /   GARAGE DRIFT", x + 30 * u, label_y(y + 12 * u, 9 * u), 9 * u, kInk, false, 0.4f * u);
    b.text("SESSION", stub, label_y(y + 12 * u, 9 * u), 9 * u, kInk, false, 0.7f * u);
    right_label(b, safe_sv(s.floor_code), right, y + 12 * u, 13 * u, kInk);
    for (float dy = 2 * u; dy < r.h - 3 * u; dy += 5 * u)
        b.rect(split, y + dy, 0.65f * u, 2.6f * u, kTrack);
    for (const float edge : {y, y + r.h}) {
        circle_fill(b, split, edge, 4 * u, kInk);
    }

    const float left = x + 12 * u;
    if (s.run_end == RunEnd::None) {
        b.text("PAUSED", left, label_y(y + 46 * u, 28 * u), 28 * u, kInk, false);
        draw_text_right(b, "一時停止", split - 12 * u, label_y(y + 48 * u, 10 * u, Face::Serif), 10 * u, kInk,
                        false, 0.5f * u, Face::Serif);
    } else {
        const char* title = s.run_end == RunEnd::Crash ? "CRASHED" :
                            s.run_end == RunEnd::Finish ? "B2 REACHED" : "NO ROUTE";
        const float size = fit_text_px(title, 25 * u, 153 * u, 12 * u);
        b.text(title, left, label_y(y + 46 * u, size), size, kInk, false);
    }
    b.rect(left, y + 65 * u, split - left - 12 * u, u, kInk);
    const char* labels[] = {s.run_end == RunEnd::None ? "Resume" : "New run",
                            "Reset run",
                            "Next floor",
                            s.show_help ? "Close controls" : "Show controls",
                            s.show_telemetry ? "Hide telemetry" : "Show telemetry",
                            s.muted ? "Unmute" : "Mute"};
    static_assert(std::size(labels) == std::size(kTicketRows));
    for (std::size_t i = 0; i < std::size(kTicketRows); ++i) {
        const auto row = ticket_row(l, i);
        const float cy = row.y + row.h * 0.5f;
        if (s.hovered == kTicketRows[i].button) b.rect(row.x, row.y, row.w, row.h, kYellow);
        b.rect(left, cy - 6 * u, 40 * u, 12 * u, kInk);
        centred(b, kTicketRows[i].key, left + 20 * u, cy, 8.0f * u, kWhite, Face::Mono);
        b.text(labels[i], left + 47 * u, label_y(cy, 10.5f * u), 10.5f * u, kInk, false);
    }

    const auto course = safe_sv(s.level_name);
    const float px = fit_text_px(course, 16 * u, right - stub, 10 * u);
    b.text(course, stub, label_y(y + 41 * u, px), px, kInk, false);
    b.text(japanese_course(course), stub, label_y(y + 55 * u, 9 * u, Face::Serif), 9 * u, kTrack, false,
           0.7f * u, Face::Serif);
    b.rect(stub, y + 65 * u, right - stub, u, kInk);
    auto points = [&](const char* name, double value, float dy) {
        b.text(name, stub, label_y(y + dy * u, 9 * u), 9 * u, kInk, false);
        char buf[64];
        const auto* p = append_with_commas(buf, value);
        const std::string_view digits{buf, static_cast<std::size_t>(p - buf)};
        right_label(b, digits, right, y + dy * u, fit_text_px(digits, 15 * u, right - stub - 34 * u, 7 * u),
                    kInk);
    };
    points("TOTAL", s.total, 79);
    points("BEST", s.best, 99);
    b.rect(stub, y + 111 * u, right - stub, 0.6f * u, kHair);
    float cy = y + 121 * u;
    for (const auto* item : {s.paint_name, s.diff_name, s.engine_map_name, s.camera_name}) {
        b.text(safe_sv(item), stub, label_y(cy, 8.2f * u, Face::Mono), 8.2f * u, kInk, false, 0, Face::Mono);
        cy += 11 * u;
    }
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

float hud_scale(std::uint32_t w, std::uint32_t h) {
    // Continuous scaling avoids halving the type one pixel below a size boundary.
    const float width = static_cast<float>(w);
    const float height = static_cast<float>(h);
    return std::clamp(std::min({width / 390.0f, height / 315.0f,
                                std::max(width / 640.0f, height / 360.0f)}), 1.0f, 10.0f);
}

std::vector<HudRect> HudLayout::panels() const {
    std::vector<HudRect> out{score, telemetry, status, tach, help, banner};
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
    if (l.pause.visible()) {
        for (std::size_t i = 0; i < std::size(kTicketRows); ++i) {
            if (ticket_row(l, i).contains(x, y)) return kTicketRows[i].button;
        }
        return HudButton::None;
    }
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
        k.handbrake == s.handbrake && k.redline == s.redline && k.rpm_max == s.rpm_max &&
        k.hovered == s.hovered &&
        k.camera_name == cam_sv && k.level_name == lvl_sv && k.floor_code == fcode_sv &&
        k.on_ramp == s.on_ramp && k.pickups_collected == s.pickups_collected &&
        k.pickups_total == s.pickups_total && k.gate_open == s.gate_open &&
        k.paint_name == paint_sv && k.diff_name == diff_sv &&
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
        b.static_key_.redline = s.redline;
        b.static_key_.rpm_max = s.rpm_max;
        b.static_key_.hovered = s.hovered;
        b.static_key_.camera_name.assign(cam_sv.data(), cam_sv.size());
        b.static_key_.level_name.assign(lvl_sv.data(), lvl_sv.size());
        b.static_key_.floor_code.assign(fcode_sv.data(), fcode_sv.size());
        b.static_key_.on_ramp = s.on_ramp;
        b.static_key_.pickups_collected = s.pickups_collected;
        b.static_key_.pickups_total = s.pickups_total;
        b.static_key_.gate_open = s.gate_open;
        b.static_key_.paint_name.assign(paint_sv.data(), paint_sv.size());
        b.static_key_.diff_name.assign(diff_sv.data(), diff_sv.size());
        b.static_key_.engine_map_name.assign(map_sv.data(), map_sv.size());

        const HudLayout& L = b.cached_layout_;
        b.begin_frame();
        if (has_pre) {
            b.rect(0, 0, W, H, {0.8f, 0.05f, 0.02f, static_cast<float>(0.22 * s.impact_flash)});
        }
        b.pre_count_ = b.vertex_;

        draw_help(b, L, s);
        draw_switches(b, L, s);
        draw_location(b, L, s);
        draw_score_face(b, L);
        draw_instruments(b, L, s);
        if (L.telemetry.visible()) draw_telemetry_face(b, L);

        b.static_end_ = b.vertex_;
        b.static_line_end_ = b.line_;
        b.static_revision_ = next_hud_revision();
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
    draw_score(b, L, s);
    draw_needles(b, L, s);
    if (L.banner.visible()) draw_banner(b, L);
    if (L.telemetry.visible()) draw_telemetry(b, L, s);
    if (s.planning && !s.paused) {
        const float scale = std::min(L.u, W / 230.f);
        b.rect(W * .5f - 107 * scale, H * .5f - 16 * scale, 214 * scale, 32 * scale, kYellow);
        centred(b, "PLANNING ROUTE", W * .5f, H * .5f, 15 * scale, kInk, Face::Mono);
    }
    if (L.pause.visible()) draw_ticket(b, L, s, W, H);

    b.end_frame();
    return L;
}

HudLayout build_hud(HudBatch& b, const HudState& s, std::uint32_t w, std::uint32_t h) {
    return build_hud_cached(b, s, w, h);
}

}  // namespace gfx
