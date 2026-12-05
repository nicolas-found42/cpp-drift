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
constexpr Rgba kPanel{0.0f, 0.0f, 0.0f, 0.45f};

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

void build_hud(HudBatch& b, const HudState& s, std::uint32_t w, std::uint32_t h) {
    b.clear();
    if (w == 0 || h == 0) return;
    const float W = static_cast<float>(w);
    const float H = static_cast<float>(h);
    const float u = static_cast<float>(hud_scale(w, h));  // font pixel size in drawable pixels
    const float m = 6.0f * u;                               // margin
    char buf[96];

    // ---- impact flash ------------------------------------------------------------------------
    if (s.impact_flash > 0.0) {
        b.rect(0, 0, W, H, {0.8f, 0.05f, 0.02f, static_cast<float>(0.22 * s.impact_flash)});
    }

    // ---- drift score (top-left) -----------------------------------------------------------
    {
        const float pw = std::min(W - 2.0f * m, 92.0f * u);
        b.rect(m - 2 * u, m - 2 * u, pw, 52.0f * u, kPanel);
        b.text(s.drifting ? "DRIFT!" : "DRIFT", m, m, u, s.drifting ? kAmber : kDim);
        const float cx = m;
        const float cy = m + 10.0f * u;
        const float bw = b.text(with_commas(s.combo), cx, cy, 2.0f * u, kWhite);
        std::snprintf(buf, sizeof buf, "X%.1f", s.multiplier);
        b.text(buf, cx + bw + 4.0f * u, cy + 7.0f * u, u, s.multiplier > 1.0 ? kAmber : kDim);
        // Angle meter: 0..90 deg.
        const float mw = pw - 6.0f * u;
        const float fill = static_cast<float>(std::clamp(s.drift_angle / 90.0, 0.0, 1.0));
        b.rect(cx, cy + 17.0f * u, mw, 2.0f * u, {1, 1, 1, 0.15f});
        b.rect(cx, cy + 17.0f * u, mw * fill, 2.0f * u, s.drifting ? kAmber : kDim);
        std::snprintf(buf, sizeof buf, "TOTAL %s", with_commas(s.total).c_str());
        b.text(buf, cx, cy + 22.0f * u, u, kWhite);
        std::snprintf(buf, sizeof buf, "BEST  %s", with_commas(s.best).c_str());
        b.text(buf, cx, cy + 31.0f * u, u, kDim);
    }

    // ---- telemetry (left, under the score): per-tyre load, grip use and slip angle --------
    float left_column_bottom = m + 50.0f * u;
    if (s.show_telemetry) {
        const float pw = std::min(W - 2.0f * m, 100.0f * u);
        const float px = m;
        const float top = left_column_bottom + 4.0f * u;
        const float ph = 76.0f * u;
        b.rect(px - 2 * u, top, pw, ph, kPanel);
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
            b.rect(bar_x, y + u, bar_w, 5.0f * u, {1, 1, 1, 0.15f});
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
        left_column_bottom = top + ph;
    }

    // ---- status (top-right) ---------------------------------------------------------------
    {
        float y = m;
        std::snprintf(buf, sizeof buf, "%3.0f FPS  PHYS %dHZ", s.fps, s.physics_hz);
        const std::string fps = buf;
        b.text(fps, W - m - HudBatch::text_width(fps, u), y, u, kDim);
        y += 10.0f * u;
        std::snprintf(buf, sizeof buf, "CAM %s", s.camera_name);
        const std::string cam = buf;
        b.text(cam, W - m - HudBatch::text_width(cam, u), y, u, kDim);
        y += 10.0f * u;
        if (s.paint_name != nullptr && s.paint_name[0] != '\0') {
            const std::string pt = s.paint_name;
            b.text(pt, W - m - HudBatch::text_width(pt, u), y, u, kDim);
            y += 10.0f * u;
        }
        if (s.diff_name != nullptr && s.diff_name[0] != '\0') {
            const std::string df = s.diff_name;
            b.text(df, W - m - HudBatch::text_width(df, u), y, u, kDim);
            y += 10.0f * u;
        }
        if (s.engine_map_name != nullptr && s.engine_map_name[0] != '\0') {
            const std::string em = s.engine_map_name;
            b.text(em, W - m - HudBatch::text_width(em, u), y, u, kDim);
            y += 10.0f * u;
        }
        if (s.muted) {
            const std::string t = "MUTED (M)";
            b.text(t, W - m - HudBatch::text_width(t, u), y, u, kRed);
            y += 10.0f * u;
        }
        if (s.controller) {
            const std::string t = "PAD";
            b.text(t, W - m - HudBatch::text_width(t, u), y, u, kCyan);
        }
    }

    // ---- tachometer + speed + gear (bottom-right) -----------------------------------------
    // Panel stacks: arc (radius R) with gear + rpm inside, then speed and mode underneath.
    const float R = 40.0f * u;
    const float panel_h = R + 62.0f * u;
    const float panel_top = H - m - panel_h;
    const float tcx = W - m - R - 4.0f * u;
    const float tcy = panel_top + 4.0f * u + R;
    {
        b.rect(tcx - R - 4 * u, panel_top, 2 * R + 8 * u, panel_h, kPanel);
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
        const std::string mode = s.manual ? "MANUAL" : "AUTO";
        b.text(mode, tcx - 0.5f * HudBatch::text_width(mode, u), tcy + 40.0f * u, u, kDim);
        // Sequential twin-turbo boost bar.
        const float bw = 2.0f * R - 4.0f * u;
        const float bx = tcx - 0.5f * bw;
        const float by = tcy + 51.0f * u;
        const float bfill = static_cast<float>(std::clamp(s.boost, 0.0, 1.0));
        b.rect(bx, by, bw, 3.0f * u, {1, 1, 1, 0.15f});
        b.rect(bx, by, bw * bfill, 3.0f * u, bfill > 0.80f ? kAmber : kCyan);
    }

    // ---- help (bottom-left), word-wrapped to the room left of the tachometer --------------
    if (s.show_help) {
        static const char* lines[] = {
            "W/UP THROTTLE  S/DOWN BRAKE (AUTO: HOLD TO REVERSE, MANUAL: Q)",
            "A D / LEFT RIGHT STEER  SPACE HANDBRAKE  SHIFT CLUTCH",
            "Q E SHIFT  T AUTO/MANUAL  V DIFF  B ENGINE MAP  C CAMERA  L LIGHTS  K PAINT",
            "R RESET  M MUTE  P PAUSE  F FULLSCREEN  G TELEMETRY  H HIDE HELP",
        };
        const float avail = std::max(40.0f * u, tcx - R - 4.0f * u - 2.0f * m);
        std::vector<std::string> wrapped;
        for (const char* l : lines) {
            for (std::string& part : wrap(l, avail, u)) wrapped.push_back(std::move(part));
        }
        const float lh = 9.0f * u;
        float y = H - m - lh * static_cast<float>(wrapped.size()) + 2.0f * u;
        const float top = left_column_bottom + 6.0f * u;  // never collide with the panels above
        if (y > top) {
            b.rect(m - 2 * u, y - 2 * u, avail + 4 * u, lh * static_cast<float>(wrapped.size()) + 2 * u,
                   kPanel);
            for (const std::string& l : wrapped) {
                b.text(l, m, y, u, kDim);
                y += lh;
            }
        }
    }

    if (s.paused) {
        const std::string t = "PAUSED";
        const float tw = HudBatch::text_width(t, 4.0f * u);
        b.text(t, 0.5f * (W - tw), 0.4f * H, 4.0f * u, kWhite);
    } else if (s.impact_flash > 0.5) {
        const std::string t = "CRASH!";
        const float tw = HudBatch::text_width(t, 3.0f * u);
        b.text(t, 0.5f * (W - tw), 0.3f * H, 3.0f * u, kRed);
    }
}

}  // namespace gfx
