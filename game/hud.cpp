#include "hud.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "font5x7.hpp"

namespace gfx {

namespace {

constexpr Rgba kWhite{0.95f, 0.95f, 0.92f, 1.0f};
constexpr Rgba kAmber{1.0f, 0.70f, 0.12f, 1.0f};
constexpr Rgba kRed{1.0f, 0.18f, 0.12f, 1.0f};
constexpr Rgba kCyan{0.35f, 0.85f, 1.0f, 1.0f};
constexpr Rgba kDim{0.55f, 0.57f, 0.60f, 1.0f};
constexpr Rgba kGreen{0.35f, 0.90f, 0.40f, 1.0f};
constexpr Rgba kPanel{0.0f, 0.0f, 0.0f, 0.45f};
constexpr Rgba kTrack{1.0f, 1.0f, 1.0f, 0.15f};

std::string with_commas(double v) {
    const long long n = std::llround(std::max(0.0, v));
    std::string digits = std::to_string(n);
    std::string out;
    int count = 0;
    for (auto it = digits.rbegin(); it != digits.rend(); ++it) {
        if (count > 0 && count % 3 == 0) out.insert(out.begin(), ',');
        out.insert(out.begin(), *it);
        ++count;
    }
    return out;
}

void quad(HudBatch& b, float x0, float y0, float x1, float y1, float x2, float y2, float x3,
          float y3, Rgba c) {
    const HudVertex v0{x0, y0, c.r, c.g, c.b, c.a};
    const HudVertex v1{x1, y1, c.r, c.g, c.b, c.a};
    const HudVertex v2{x2, y2, c.r, c.g, c.b, c.a};
    const HudVertex v3{x3, y3, c.r, c.g, c.b, c.a};
    b.verts.insert(b.verts.end(), {v0, v1, v2, v0, v2, v3});
}

/// Greedy word wrap to `max_px` at `scale`.
std::vector<std::string> wrap(const std::string& line, float max_px, float scale) {
    std::vector<std::string> out;
    std::string cur;
    std::size_t i = 0;
    while (i < line.size()) {
        std::size_t j = line.find(' ', i);
        if (j == std::string::npos) j = line.size();
        const std::string word = line.substr(i, j - i);
        const std::string trial = cur.empty() ? word : cur + " " + word;
        if (!cur.empty() && HudBatch::text_width(trial, scale) > max_px) {
            out.push_back(cur);
            cur = word;
        } else {
            cur = trial;
        }
        i = j + 1;
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

}  // namespace

void HudBatch::rect(float x, float y, float w, float h, Rgba c) {
    quad(*this, x, y, x + w, y, x + w, y + h, x, y + h, c);
}

float HudBatch::text_width(const std::string& s, float scale) {
    return static_cast<float>(font::text_width(s.c_str())) * scale;
}

float HudBatch::text(const std::string& s, float x, float y, float scale, Rgba c, bool shadow) {
    if (shadow) {
        const float o = std::max(1.0f, std::floor(scale * 0.5f));
        text(s, x + o, y + o, scale, {0.0f, 0.0f, 0.0f, 0.65f * c.a}, false);
    }
    float cx = x;
    for (const char ch : s) {
        const font::Glyph g = font::glyph(ch);
        for (int row = 0; row < font::kRows; ++row) {
            int run = -1;
            for (int col = 0; col <= g.width; ++col) {
                const bool on = col < g.width && font::pixel(g, col, row);
                if (on && run < 0) run = col;
                if (!on && run >= 0) {
                    rect(cx + static_cast<float>(run) * scale, y + static_cast<float>(row) * scale,
                         static_cast<float>(col - run) * scale, scale, c);
                    run = -1;
                }
            }
        }
        cx += static_cast<float>(font::advance(ch)) * scale;
    }
    return cx - x - scale;
}

int hud_scale(std::uint32_t w, std::uint32_t h) {
    const int by_height = static_cast<int>(h / 300u);
    const int by_width = static_cast<int>(w / 330u);
    return std::clamp(std::min(by_height, by_width), 1, 10);
}

namespace {

struct StatusLine {
    std::string text;
    Rgba colour;
};

std::vector<StatusLine> status_lines(const HudState& s, bool compact) {
    std::vector<StatusLine> out;
    char buf[64];
    std::snprintf(buf, sizeof buf, "%3.0f FPS  PHYS %dHZ", s.fps, s.physics_hz);
    out.push_back({buf, kDim});
    const bool level = s.level_name != nullptr && s.level_name[0] != '\0';
    // Compact: the level rides on the camera line, one line shorter, for windows too short for both.
    if (compact && level) {
        std::snprintf(buf, sizeof buf, "CAM %s  %s", s.camera_name, s.level_name);
    } else {
        std::snprintf(buf, sizeof buf, "CAM %s", s.camera_name);
    }
    out.push_back({buf, kDim});
    if (level && !compact) out.push_back({s.level_name, kDim});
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

constexpr const char* kHelp[] = {
    "W/UP THROTTLE  S/DOWN BRAKE (AUTO: HOLD TO REVERSE, MANUAL: Q)",
    "A D / LEFT RIGHT STEER  SPACE HANDBRAKE  SHIFT CLUTCH",
    "Q E SHIFT  T AUTO/MANUAL  V DIFF  B ENGINE MAP  X ASSIST",
    "C CAMERA  L LIGHTS  K PAINT  N LEVEL  G TELEMETRY  H HIDE HELP",
    "R RESET  M MUTE  P/ESC PAUSE  F FULLSCREEN  CMD+Q/CTRL+Q QUIT",
    "BRAKE. TURN. FEED THROTTLE.",
};

/// Height of one text line at `scale`, shadow included.
float line_h(float scale) { return 7.0f * scale + std::max(1.0f, std::floor(scale * 0.5f)); }

Rgba lerp(Rgba a, Rgba b, float t) {
    return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t, a.a + (b.a - a.a) * t};
}

/// Green at the static load, amber at 1.35x, red from 1.7x; unloaded tyres fade to dim.
Rgba load_colour(double load_n, double ref_n) {
    const double n = ref_n > 0.0 ? std::max(load_n, 0.0) / ref_n : 0.0;
    if (n < 1.0) return lerp(kDim, kGreen, static_cast<float>(std::clamp(n, 0.0, 1.0)));
    const float t = static_cast<float>(std::clamp((n - 1.0) / 0.7, 0.0, 1.0));
    return t < 0.5f ? lerp(kGreen, kAmber, 2.0f * t) : lerp(kAmber, kRed, 2.0f * t - 1.0f);
}

}  // namespace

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
    const float W = static_cast<float>(w);
    const float H = static_cast<float>(h);
    const float u = static_cast<float>(hud_scale(w, h));
    const float m = 6.0f * u;
    L.u = u;
    L.m = m;

    // ---- left column: score, 2x2 buttons, telemetry -----------------------------------------
    const float pw = std::min(W - 2.0f * m, 92.0f * u);
    L.score = {m - 2.0f * u, m - 2.0f * u, pw, 52.0f * u};
    const float bgap = 2.0f * u;
    const float bw = 0.5f * (pw - bgap);
    const float bh = 11.0f * u;
    const float btop = L.score.y + L.score.h + 3.0f * u;
    for (std::size_t i = 0; i < L.buttons.size(); ++i) {
        const float col = static_cast<float>(i % 2);
        const float row = static_cast<float>(i / 2);
        L.buttons[i] = {L.score.x + col * (bw + bgap), btop + row * (bh + bgap), bw, bh};
    }
    float left_bottom = btop + 2.0f * bh + bgap;
    if (s.show_telemetry) {
        L.telemetry = {m - 2.0f * u, left_bottom + 3.0f * u, std::min(W - 2.0f * m, 100.0f * u), 76.0f * u};
        left_bottom = L.telemetry.y + L.telemetry.h;
    }
    float left_right = L.score.x + L.score.w;
    if (L.telemetry.visible()) left_right = std::max(left_right, L.telemetry.x + L.telemetry.w);

    // ---- right column: status on top, tachometer at the bottom, load/G panel above it ------
    const float R = 40.0f * u;
    const float tach_h = R + 62.0f * u;
    L.tach = {W - m - 2.0f * R - 8.0f * u, H - m - tach_h, 2.0f * R + 8.0f * u, tach_h};
    for (const bool compact : {false, true}) {
        const std::vector<StatusLine> lines = status_lines(s, compact);
        float sw = 0.0f;
        for (const StatusLine& l : lines) sw = std::max(sw, HudBatch::text_width(l.text, u));
        L.status = {W - m - sw - u, m - u, sw + 2.0f * u,
                    static_cast<float>(lines.size()) * 10.0f * u - 10.0f * u + line_h(u) + 2.0f * u};
        L.status_compact = compact;
        if (!L.status.overlaps(L.tach)) break;
    }
    const HudRect chassis{L.tach.x, L.tach.y - 4.0f * u - 46.0f * u, L.tach.w, 46.0f * u};
    if (!chassis.overlaps(L.status) && chassis.y >= m && chassis.x >= left_right + 4.0f * u) {
        L.chassis = chassis;
    }
    const float right_left = L.chassis.visible() ? std::min(L.tach.x, L.chassis.x) : L.tach.x;

    // ---- help (bottom-left), wrapped to the room left of the tachometer --------------------
    if (s.show_help) {
        const float avail = std::max(40.0f * u, right_left - 4.0f * u - 2.0f * m);
        std::vector<std::string> wrapped;
        for (const char* l : kHelp) {
            for (std::string& part : wrap(l, avail, u)) wrapped.push_back(std::move(part));
        }
        const float lh = 9.0f * u;
        const float y = H - m - lh * static_cast<float>(wrapped.size()) + 2.0f * u;
        const HudRect help{m - 2.0f * u, y - 2.0f * u, avail + 4.0f * u,
                           lh * static_cast<float>(wrapped.size()) + 2.0f * u};
        bool clear = y > left_bottom + 6.0f * u;
        for (const HudRect& r : {L.status, L.chassis, L.tach}) clear = clear && !help.overlaps(r);
        if (clear) {
            L.help = help;
            L.help_lines = std::move(wrapped);
        }
    }

    // ---- centre banner: drift state, pillar clip, chain, banked points, crash -------------
    char buf[96];
    if (!s.paused) {
        if (s.impact_flash > 0.5) {
            L.banner_title = "CRASH!";
            L.banner_colour = kRed;
        } else if (s.drifting) {
            L.banner_title = s.near_pillar ? "PILLAR CLIP!" : (s.scraping ? "SCRAPING" : "DRIFT!");
            L.banner_colour = s.near_pillar ? kCyan : (s.scraping ? kRed : kAmber);
        } else if (s.combo > 0.0) {
            L.banner_title = "LINK IT";
            L.banner_colour = kDim;
        } else if (s.banked > 0.0 && s.banked_age < 1.6) {
            L.banner_title = "+" + with_commas(s.banked);
            L.banner_colour = kAmber;
            L.banner_line = "BANKED";
        }
        if (s.impact_flash <= 0.5 && s.combo > 0.0) {
            std::snprintf(buf, sizeof buf, "+%s X%.1f", with_commas(s.combo).c_str(), s.multiplier);
            L.banner_line = buf;
            if (s.links > 0) {
                std::snprintf(buf, sizeof buf, "  %d LINKED", s.links);
                L.banner_line += buf;
            }
        }
    }
    if (!L.banner_title.empty()) {
        const float gap_l = left_right + 4.0f * u;
        const float gap_r = L.status.x - 4.0f * u;
        for (const float k : {3.0f, 2.0f, 1.0f}) {
            const float sc = k * u;
            const float tw = std::max(HudBatch::text_width(L.banner_title, sc),
                                      HudBatch::text_width(L.banner_line, u));
            const float bh_ = line_h(sc) + (L.banner_line.empty() ? 0.0f : 3.0f * u + line_h(u)) + 4.0f * u;
            const HudRect r{std::floor(0.5f * (W - tw)) - 3.0f * u, std::floor(0.22f * H), tw + 6.0f * u, bh_};
            bool ok = r.x >= gap_l && r.x + r.w <= gap_r && r.y + r.h <= H - m;
            for (const HudRect& o : {L.help, L.chassis, L.tach}) ok = ok && !r.overlaps(o);
            if (ok) {
                L.banner = r;
                L.banner_scale = sc;
                break;
            }
        }
    }

    if (s.paused) {
        const float ww = std::min(W - 2.0f * m, 150.0f * u);
        const float hh = 56.0f * u;
        L.pause = {std::floor(0.5f * (W - ww)), std::floor(0.5f * (H - hh)), ww, hh};
    }
    return L;
}

HudLayout build_hud(HudBatch& b, const HudState& s, std::uint32_t w, std::uint32_t h) {
    b.clear();
    const HudLayout L = hud_layout(s, w, h);
    if (w == 0 || h == 0) return L;
    const float W = static_cast<float>(w);
    const float H = static_cast<float>(h);
    const float u = L.u;
    const float m = L.m;
    char buf[96];

    // ---- impact flash ------------------------------------------------------------------------
    if (s.impact_flash > 0.0) {
        b.rect(0, 0, W, H, {0.8f, 0.05f, 0.02f, static_cast<float>(0.22 * s.impact_flash)});
    }

    // ---- drift score (top-left) -----------------------------------------------------------
    {
        const float pw = L.score.w;
        b.rect(L.score.x, L.score.y, L.score.w, L.score.h, kPanel);
        b.text(s.drifting ? "DRIFT!" : "DRIFT", m, m, u, s.drifting ? kAmber : kDim);
        const double slip = std::isfinite(s.slip_deg) ? s.slip_deg : 0.0;
        std::snprintf(buf, sizeof buf, "SLIP %.0f", std::min(std::abs(slip), 179.0));
        const std::string slip_txt = buf;
        b.text(slip_txt, L.score.x + pw - 4.0f * u - HudBatch::text_width(slip_txt, u), m, u,
               s.drifting ? kWhite : kDim);
        const float cx = m;
        const float cy = m + 10.0f * u;
        const float bw = b.text(with_commas(s.combo), cx, cy, 2.0f * u, kWhite);
        std::snprintf(buf, sizeof buf, "X%.1f", s.multiplier);
        b.text(buf, cx + bw + 4.0f * u, cy + 7.0f * u, u, s.multiplier > 1.0 ? kAmber : kDim);
        // Signed slip gauge: centre zero, fills toward the side the tail hangs out, 90 deg full.
        const float mw = pw - 6.0f * u;
        const float mid = cx + std::floor(0.5f * mw);
        const float half = static_cast<float>(std::clamp(std::abs(slip) / 90.0, 0.0, 1.0)) * 0.5f * mw;
        b.rect(cx, cy + 17.0f * u, mw, 2.0f * u, kTrack);
        b.rect(slip > 0.0 ? mid - half : mid, cy + 17.0f * u, half, 2.0f * u, s.drifting ? kAmber : kDim);
        b.rect(mid, cy + 16.0f * u, std::max(1.0f, std::floor(0.5f * u)), 4.0f * u, kWhite);
        std::snprintf(buf, sizeof buf, "TOTAL %s", with_commas(s.total).c_str());
        b.text(buf, cx, cy + 22.0f * u, u, kWhite);
        std::snprintf(buf, sizeof buf, "BEST  %s", with_commas(s.best).c_str());
        b.text(buf, cx, cy + 31.0f * u, u, kDim);
    }

    // ---- buttons (clickable: main hit-tests the same rects) --------------------------------
    for (std::size_t i = 0; i < L.buttons.size(); ++i) {
        const HudRect& r = L.buttons[i];
        const auto id = static_cast<HudButton>(i);
        const bool active = (id == HudButton::Mute && s.muted) || (id == HudButton::Pause && s.paused);
        b.rect(r.x, r.y, r.w, r.h, kPanel);
        b.rect(r.x, r.y + r.h - std::max(1.0f, std::floor(0.5f * u)), r.w, std::max(1.0f, std::floor(0.5f * u)),
               active ? kAmber : kTrack);
        const std::string label = button_label(id, s);
        b.text(label, r.x + std::floor(0.5f * (r.w - HudBatch::text_width(label, u))), r.y + 2.0f * u, u,
               active ? kAmber : kWhite);
    }

    // ---- telemetry (left, under the buttons): per-tyre load, grip use and slip angle ------
    if (L.telemetry.visible()) {
        const float pw = L.telemetry.w;
        const float px = m;
        const float top = L.telemetry.y;
        b.rect(L.telemetry.x, top, pw, L.telemetry.h, kPanel);
        float y = top + 2.0f * u;
        b.text("TELEMETRY", px, y, u, kDim);
        y += 10.0f * u;
        const float bar_x = px + 42.0f * u;
        const float bar_w = 32.0f * u;
        const float right = px + pw - 6.0f * u;
        b.text("KN", px + 16.0f * u, y, u, kDim);
        b.text("GRIP", bar_x, y, u, kDim);
        b.text("DEG", right - HudBatch::text_width("DEG", u), y, u, kDim);
        y += 9.0f * u;
        static const char* names[] = {"FL", "FR", "RL", "RR"};
        for (std::size_t i = 0; i < s.wheels.size(); ++i) {
            const HudWheel& wh = s.wheels[i];
            b.text(names[i], px, y, u, kWhite);
            std::snprintf(buf, sizeof buf, "%.1f", std::clamp(wh.load_n / 1000.0, 0.0, 99.9));
            b.text(buf, px + 16.0f * u, y, u, kWhite);
            const float use = static_cast<float>(std::clamp(wh.utilization, 0.0, 1.0));
            const Rgba bc = wh.combined_slip > 1.0 ? kRed : (use > 0.85f ? kAmber : kCyan);
            b.rect(bar_x, y + u, bar_w, 5.0f * u, kTrack);
            b.rect(bar_x, y + u, bar_w * use, 5.0f * u, bc);
            const double deg = std::min(std::abs(wh.slip_angle) * 57.29577951308232, 99.0);
            std::snprintf(buf, sizeof buf, "%.0f", deg);
            const std::string sl = buf;
            b.text(sl, right - HudBatch::text_width(sl, u), y, u,
                   wh.combined_slip > 1.0 ? kRed : kWhite);
            y += 9.0f * u;
        }
        y += 2.0f * u;
        std::snprintf(buf, sizeof buf, "LSD %.0f NM", std::abs(s.diff_lock_nm));
        b.text(buf, px, y, u, kWhite);
        y += 9.0f * u;
        const double steer_deg = s.steer_angle * 57.29577951308232;
        // Reversing flips which way a given lock yaws the car, so compare against travel.
        const bool counter = s.steer_angle * s.yaw_rate * s.forward_speed < 0.0 &&
                             std::abs(steer_deg) > 1.0 && std::abs(s.yaw_rate) > 0.05 &&
                             std::abs(s.forward_speed) > 1.0;
        std::snprintf(buf, sizeof buf, "%s %.0f%s", counter ? "COUNTER" : "STEER",
                      std::min(std::abs(steer_deg), 99.0),
                      steer_deg > 0.5 ? "L" : (steer_deg < -0.5 ? "R" : ""));
        b.text(buf, px, y, u, counter ? kAmber : kWhite);
    }

    // ---- status (top-right) ---------------------------------------------------------------
    {
        float y = m;
        for (const StatusLine& l : status_lines(s, L.status_compact)) {
            b.text(l.text, W - m - HudBatch::text_width(l.text, u), y, u, l.colour);
            y += 10.0f * u;
        }
    }

    // ---- load pads and G-ball (above the tachometer) --------------------------------------
    if (L.chassis.visible()) {
        const HudRect& c = L.chassis;
        b.rect(c.x, c.y, c.w, c.h, kPanel);
        b.text("LOAD", c.x + 4.0f * u, c.y + 2.0f * u, u, kDim);
        b.text("G", c.x + c.w - 4.0f * u - HudBatch::text_width("G", u), c.y + 2.0f * u, u, kDim);
        // Top-down car, nose up, a pad per tyre.
        const float body_w = 12.0f * u;
        const float body_h = 28.0f * u;
        const float bx = c.x + 12.0f * u;
        const float by = c.y + 12.0f * u;
        b.rect(bx, by, body_w, body_h, kTrack);
        const float pad_w = 5.0f * u;
        const float pad_h = 8.0f * u;
        const std::array<std::array<float, 2>, 4> at{{{bx - pad_w - u, by + u},
                                                      {bx + body_w + u, by + u},
                                                      {bx - pad_w - u, by + body_h - pad_h - u},
                                                      {bx + body_w + u, by + body_h - pad_h - u}}};
        for (std::size_t i = 0; i < 4; ++i) {
            b.rect(at[i][0], at[i][1], pad_w, pad_h, load_colour(s.wheels[i].load_n, s.load_ref_n));
        }
        // G-ball: the felt force, +-1.2 g to the box edge.
        const float gs = 28.0f * u;
        const float gx = c.x + c.w - 4.0f * u - gs;
        const float gy = c.y + 12.0f * u;
        const float line = std::max(1.0f, std::floor(0.5f * u));
        b.rect(gx, gy, gs, gs, kTrack);
        b.rect(gx + 0.5f * gs - 0.5f * line, gy, line, gs, kPanel);
        b.rect(gx, gy + 0.5f * gs - 0.5f * line, gs, line, kPanel);
        auto g = [](double v) { return std::isfinite(v) ? std::clamp(v / 1.2, -1.0, 1.0) : 0.0; };
        const float ball = 4.0f * u;
        const float ox = static_cast<float>(g(s.accel_lat_g)) * 0.5f * (gs - ball);
        const float oy = static_cast<float>(g(s.accel_long_g)) * 0.5f * (gs - ball);
        const double gmag = std::hypot(g(s.accel_lat_g), g(s.accel_long_g));
        b.rect(gx + 0.5f * (gs - ball) + ox, gy + 0.5f * (gs - ball) + oy, ball, ball,
               gmag > 0.85 ? kAmber : kWhite);
    }

    // ---- tachometer + speed + gear (bottom-right) -----------------------------------------
    // Panel stacks: arc (radius R) with gear + rpm inside, then speed and mode underneath.
    const float R = 40.0f * u;
    const float tcx = L.tach.x + R + 4.0f * u;
    const float tcy = L.tach.y + 4.0f * u + R;
    {
        b.rect(L.tach.x, L.tach.y, L.tach.w, L.tach.h, kPanel);
        const int segs = 45;
        const double frac = std::clamp(s.rpm / s.rpm_max, 0.0, 1.0);
        const bool limiter = s.rpm > s.redline;
        const bool blink_on = std::fmod(std::max(s.time_s, 0.0) * 8.0, 1.0) < 0.5;  // 8 Hz
        const float a0 = 3.14159265f * 1.15f;  // start (lower-left)
        const float a1 = -3.14159265f * 0.15f;  // end (lower-right)
        for (int i = 0; i < segs; ++i) {
            const float t0 = static_cast<float>(i) / static_cast<float>(segs);
            const float t1 = (static_cast<float>(i) + 0.72f) / static_cast<float>(segs);
            const float b0 = a0 + (a1 - a0) * t0;
            const float b1 = a0 + (a1 - a0) * t1;
            const float ri = R * 0.80f;
            const float ro = R * (i % 5 == 0 ? 1.0f : 0.94f);
            const double seg_rpm = t0 * s.rpm_max;
            const bool lit = t0 < frac;
            Rgba c = seg_rpm >= s.redline ? kRed : (seg_rpm >= s.redline - 1500.0 ? kAmber : kWhite);
            if (!lit) c = {c.r * 0.25f, c.g * 0.25f, c.b * 0.25f, 0.8f};
            if (limiter && lit && blink_on) c = kRed;
            quad(b, tcx + std::cos(b0) * ri, tcy - std::sin(b0) * ri,
                 tcx + std::cos(b0) * ro, tcy - std::sin(b0) * ro,
                 tcx + std::cos(b1) * ro, tcy - std::sin(b1) * ro,
                 tcx + std::cos(b1) * ri, tcy - std::sin(b1) * ri, c);
        }
        // Gear (big), mode, speed.
        const std::string gear = s.gear < 0 ? "R" : std::to_string(s.gear);
        const float gw = HudBatch::text_width(gear, 4.0f * u);
        b.text(gear, tcx - 0.5f * gw, tcy - 24.0f * u, 4.0f * u, limiter ? kRed : kWhite);
        std::snprintf(buf, sizeof buf, "%.0f RPM", s.rpm);
        const std::string rpm = buf;
        b.text(rpm, tcx - 0.5f * HudBatch::text_width(rpm, u), tcy + 8.0f * u, u, kDim);
        std::snprintf(buf, sizeof buf, "%.0f", s.speed_kmh);
        const std::string spd = buf;
        const float sw = HudBatch::text_width(spd, 2.0f * u);
        const float kw = HudBatch::text_width("KM/H", u);
        const float sx = tcx - 0.5f * (sw + 3.0f * u + kw);
        b.text(spd, sx, tcy + 22.0f * u, 2.0f * u, kWhite);
        b.text("KM/H", sx + sw + 3.0f * u, tcy + 29.0f * u, u, kDim);
        const std::string mode = s.handbrake ? "HANDBRAKE" : (s.manual ? "13B-REW MANUAL" : "13B-REW  AUTO");
        b.text(mode, tcx - 0.5f * HudBatch::text_width(mode, u), tcy + 40.0f * u, u,
               s.handbrake ? kRed : kDim);
        // Sequential twin-turbo boost bar.
        const float bw = 2.0f * R - 4.0f * u;
        const float bx = tcx - 0.5f * bw;
        const float by = tcy + 51.0f * u;
        const float bfill = static_cast<float>(std::clamp(s.boost, 0.0, 1.0));
        b.rect(bx, by, bw, 3.0f * u, kTrack);
        b.rect(bx, by, bw * bfill, 3.0f * u, bfill > 0.80f ? kAmber : kCyan);
    }

    // ---- help (bottom-left) ----------------------------------------------------------------
    if (L.help.visible()) {
        b.rect(L.help.x, L.help.y, L.help.w, L.help.h, kPanel);
        float y = L.help.y + 2.0f * u;
        for (const std::string& l : L.help_lines) {
            b.text(l, m, y, u, kDim);
            y += 9.0f * u;
        }
    }

    // ---- centre banner ---------------------------------------------------------------------
    if (L.banner.visible()) {
        const HudRect& r = L.banner;
        b.rect(r.x, r.y, r.w, r.h, kPanel);
        const float sc = L.banner_scale;
        const float tw = HudBatch::text_width(L.banner_title, sc);
        b.text(L.banner_title, std::floor(r.x + 0.5f * (r.w - tw)), r.y + 2.0f * u, sc, L.banner_colour);
        if (!L.banner_line.empty()) {
            const float lw = HudBatch::text_width(L.banner_line, u);
            b.text(L.banner_line, std::floor(r.x + 0.5f * (r.w - lw)), r.y + 2.0f * u + line_h(sc) + 3.0f * u, u,
                   kWhite);
        }
    }

    // ---- pause panel: dims the scene, says how to resume -----------------------------------
    if (L.pause.visible()) {
        b.rect(0, 0, W, H, {0.0f, 0.0f, 0.0f, 0.35f});
        const HudRect& r = L.pause;
        b.rect(r.x, r.y, r.w, r.h, kPanel);
        const float big = r.w >= HudBatch::text_width("PAUSED", 4.0f * u) + 4.0f * u ? 4.0f * u : 2.0f * u;
        const std::string t = "PAUSED";
        b.text(t, std::floor(r.x + 0.5f * (r.w - HudBatch::text_width(t, big))), r.y + 4.0f * u, big, kWhite);
        const std::string resume = "P / ESC TO RESUME";
        b.text(resume, std::floor(r.x + 0.5f * (r.w - HudBatch::text_width(resume, u))), r.y + 37.0f * u, u,
               kAmber);
        const std::string more = "R RESET  CMD+Q QUIT";
        b.text(more, std::floor(r.x + 0.5f * (r.w - HudBatch::text_width(more, u))), r.y + 46.0f * u, u, kDim);
    }
    return L;
}

}  // namespace gfx
