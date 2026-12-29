#include "hud.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string_view>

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

std::atomic<std::uint64_t> g_next_hud_revision{1};
std::uint64_t next_hud_revision() noexcept {
    return g_next_hud_revision.fetch_add(1, std::memory_order_relaxed);
}

constexpr std::string_view safe_sv(const char* p) noexcept {
    return p != nullptr ? std::string_view(p) : std::string_view{};
}

/// Append unsigned integer digits to `p` and return new end pointer.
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

/// Append unsigned integer formatted with thousands commas.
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

/// Banker's-rounded `%.0f` for non-negative finite values (matches `snprintf`), with fallback.
char* append_fixed0(char* p, std::size_t cap, double v) noexcept {
    if (std::isfinite(v) && v >= 0.0 && v < 1e15) {
        const auto n = static_cast<unsigned long long>(std::rint(v));
        return append_ull(p, n);
    }
    const int n = std::snprintf(p, cap, "%.0f", v);
    return n > 0 ? p + std::min<std::size_t>(static_cast<std::size_t>(n), cap - 1) : p;
}

/// Banker's-rounded `%.1f` for non-negative finite values (matches `snprintf`), with fallback.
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

/// Matches `snprintf(buf, sizeof buf, "%3.0f FPS  PHYS %dHZ", fps, physics_hz)`.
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

struct StatusLine {
    std::string text;
    Rgba colour;
};

/// Status lines AFTER the top FPS line (all static between mode/course/camera switches).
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
    if (!lvl.empty() && !compact) out.push_back({std::string(lvl), kDim});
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

struct TachSegmentGeom {
    float c0, s0, c1, s1;
    float ri_scale, ro_scale;
    float t0;
};

constexpr int kTachSegs = 45;

const std::array<TachSegmentGeom, kTachSegs>& tach_segments() noexcept {
    static const auto kTable = [] {
        std::array<TachSegmentGeom, kTachSegs> out{};
        constexpr float a0 = 3.14159265f * 1.15f;
        constexpr float a1 = -3.14159265f * 0.15f;
        for (int i = 0; i < kTachSegs; ++i) {
            const float t0 = static_cast<float>(i) / static_cast<float>(kTachSegs);
            const float t1 = (static_cast<float>(i) + 0.72f) / static_cast<float>(kTachSegs);
            const float b0 = a0 + (a1 - a0) * t0;
            const float b1 = a0 + (a1 - a0) * t1;
            out[static_cast<std::size_t>(i)] = {
                std::cos(b0), std::sin(b0), std::cos(b1), std::sin(b1),
                0.80f, (i % 5 == 0) ? 1.0f : 0.94f, t0};
        }
        return out;
    }();
    return kTable;
}

/// Computes the static layout fields (everything except the transient centre banner).
void compute_static_layout(HudLayout& L, const HudState& s, std::uint32_t w, std::uint32_t h,
                           int fps_width_px) {
    L = HudLayout{};
    if (w == 0 || h == 0) return;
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
    const float fps_w = static_cast<float>(fps_width_px) * u;
    for (const bool compact : {false, true}) {
        const std::vector<StatusLine> lines = static_status_lines(s, compact);
        float sw = fps_w;
        for (const StatusLine& l : lines) sw = std::max(sw, HudBatch::text_width(l.text, u));
        const std::size_t total_lines = lines.size() + 1;
        L.status = {W - m - sw - u, m - u, sw + 2.0f * u,
                    static_cast<float>(total_lines) * 10.0f * u - 10.0f * u + line_h(u) + 2.0f * u};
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

    if (s.paused) {
        const float ww = std::min(W - 2.0f * m, 150.0f * u);
        const float hh = 56.0f * u;
        L.pause = {std::floor(0.5f * (W - ww)), std::floor(0.5f * (H - hh)), ww, hh};
    }
}

/// Updates only the transient centre banner fields of `L` without touching static layout or allocating
/// when the banner is hidden or unchanged.
void update_banner_layout(HudLayout& L, const HudState& s, std::uint32_t w, std::uint32_t h) {
    L.banner = HudRect{};
    L.banner_scale = 1.0f;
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
        title_sv = s.circling ? "CIRCLING!"
                              : (s.near_pillar ? "PILLAR CLIP!"
                                               : (s.scraping ? "SCRAPING" : "DRIFT!"));
        colour = s.circling ? kRed : (s.near_pillar ? kCyan : (s.scraping ? kRed : kAmber));
    } else if (s.combo > 0.0) {
        title_sv = "LINK IT";
        colour = kDim;
    } else if (s.banked > 0.0 && s.banked_age < 1.6) {
        char* p = title_buf;
        *p++ = '+';
        p = append_with_commas(p, s.banked);
        title_sv = {title_buf, static_cast<std::size_t>(p - title_buf)};
        colour = kAmber;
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
    float line_w = HudBatch::text_width(line_sv, u);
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
        line_w = HudBatch::text_width(line_sv, u);
    }
    const float line_extra = line_sv.empty() ? 0.0f : 3.0f * u + line_h(u);
    for (const float k : {3.0f, 2.0f, 1.0f}) {
        const float sc = k * u;
        const float tw = std::max(HudBatch::text_width(title_sv, sc), line_w);
        const float bw = tw + 6.0f * u;
        const float bh = line_h(sc) + line_extra + 4.0f * u;
        const float centered_x = std::floor(0.5f * (W - tw)) - 3.0f * u;
        const float rx = (gap_r - gap_l >= bw) ? std::clamp(centered_x, gap_l, gap_r - bw) : centered_x;
        const HudRect r{rx, std::floor(0.22f * H), bw, bh};
        bool ok = r.x >= gap_l && r.x + r.w <= gap_r && r.y + r.h <= H - m;
        for (const HudRect& o : {L.help, L.chassis, L.tach}) ok = ok && !r.overlaps(o);
        if (ok) {
            L.banner = r;
            L.banner_scale = sc;
            break;
        }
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

void HudBatch::quad(float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3, Rgba c) {
    HudVertex* const v = append(6);
    v[0] = {x0, y0, c.r, c.g, c.b, c.a};
    v[1] = {x1, y1, c.r, c.g, c.b, c.a};
    v[2] = {x2, y2, c.r, c.g, c.b, c.a};
    v[3] = v[0];
    v[4] = v[2];
    v[5] = {x3, y3, c.r, c.g, c.b, c.a};
}

void HudBatch::rect(float x, float y, float w, float h, Rgba c) {
    quad(x, y, x + w, y, x + w, y + h, x, y + h, c);
}

float HudBatch::text_width(std::string_view s, float scale) {
    return static_cast<float>(font::text_width(s)) * scale;
}

float HudBatch::text(std::string_view s, float x, float y, float scale, Rgba c, bool shadow) {
    if (line_ == lines_.size()) lines_.emplace_back();
    Line& line = lines_[line_++];
    if (line.begin == vertex_ && line.end > line.begin && line.x == x && line.y == y && line.scale == scale &&
        line.colour == c && line.shadow == shadow && line.equals(s)) {
        vertex_ = line.end;
        return line.width;
    }
    line.begin = vertex_;
    if (shadow) {
        const float o = std::max(1.0f, std::floor(scale * 0.5f));
        glyphs(s, x + o, y + o, scale, {0.0f, 0.0f, 0.0f, 0.65f * c.a});
    }
    line.width = glyphs(s, x, y, scale, c);
    line.end = vertex_;
    line.assign(s);
    line.x = x;
    line.y = y;
    line.scale = scale;
    line.colour = c;
    line.shadow = shadow;
    return line.width;
}

float HudBatch::glyphs(std::string_view s, float x, float y, float scale, Rgba c) {
    std::size_t run_count = 0;
    for (const char ch : s) run_count += font::runs(ch).count;
    HudVertex* out = append(run_count * 6);
    float cx = x;
    for (const char ch : s) {
        const font::GlyphRuns& g = font::runs(ch);
        for (std::size_t i = 0; i < g.count; ++i) {
            const font::Run run = g.runs[i];
            const float x0 = cx + static_cast<float>(run.col) * scale;
            const float y0 = y + static_cast<float>(run.row) * scale;
            const float x1 = x0 + static_cast<float>(run.length) * scale;
            const float y1 = y0 + scale;
            out[0] = {x0, y0, c.r, c.g, c.b, c.a};
            out[1] = {x1, y0, c.r, c.g, c.b, c.a};
            out[2] = {x1, y1, c.r, c.g, c.b, c.a};
            out[3] = out[0];
            out[4] = out[2];
            out[5] = {x0, y1, c.r, c.g, c.b, c.a};
            out += 6;
        }
        cx += static_cast<float>(g.width + 1) * scale;
    }
    return cx - x - scale;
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
    char fps_buf[64];
    const std::string_view fps_sv = format_fps_line(fps_buf, s.fps, s.physics_hz);
    compute_static_layout(L, s, w, h, font::text_width(fps_sv));
    update_banner_layout(L, s, w, h);
    return L;
}

const HudLayout& build_hud_cached(HudBatch& b, const HudState& s, std::uint32_t w, std::uint32_t h) {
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

    char fps_buf[64];
    const std::string_view fps_sv = format_fps_line(fps_buf, s.fps, s.physics_hz);
    const int fps_width_px = font::text_width(fps_sv);
    const bool fps_split = std::isfinite(s.fps) && s.fps >= 0.0 && s.fps < 1e9 && s.physics_hz >= 0;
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
        k.fps_width_px == fps_width_px && k.fps_split == fps_split &&
        k.camera_name == cam_sv && k.level_name == lvl_sv &&
        k.floor_code == fcode_sv && k.on_ramp == s.on_ramp &&
        k.paint_name == paint_sv && k.diff_name == diff_sv && k.engine_map_name == map_sv;

    const float W = static_cast<float>(w);
    const float H = static_cast<float>(h);

    if (!static_unchanged) {
        compute_static_layout(b.cached_layout_, s, w, h, fps_width_px);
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
        b.static_key_.fps_width_px = fps_width_px;
        b.static_key_.fps_split = fps_split;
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
        const float R = 40.0f * u;
        const float tcx = L.tach.x + R + 4.0f * u;
        const float tcy = L.tach.y + 4.0f * u + R;

        b.begin_frame();
        if (has_pre) {
            b.rect(0, 0, W, H, {0.8f, 0.05f, 0.02f, static_cast<float>(0.22 * s.impact_flash)});
        }
        b.pre_count_ = b.vertex_;

        // ---- static panels (non-overlapping, cached on GPU) --------------------------------
        // 1. help (bottom-left)
        if (L.help.visible()) {
            b.rect(L.help.x, L.help.y, L.help.w, L.help.h, kPanel);
            float y = L.help.y + 2.0f * u;
            for (const std::string& l : L.help_lines) {
                b.text(l, m, y, u, kDim);
                y += 9.0f * u;
            }
        }

        // 2. buttons (clickable: main hit-tests the same rects)
        const float accent_h = std::max(1.0f, std::floor(0.5f * u));
        for (std::size_t i = 0; i < L.buttons.size(); ++i) {
            const HudRect& r = L.buttons[i];
            const auto id = static_cast<HudButton>(i);
            const bool active = (id == HudButton::Mute && s.muted) || (id == HudButton::Pause && s.paused);
            b.rect(r.x, r.y, r.w, r.h, kPanel);
            b.rect(r.x, r.y + r.h - accent_h, r.w, accent_h, active ? kAmber : kTrack);
            const std::string_view label = button_label(id, s);
            b.text(label, r.x + std::floor(0.5f * (r.w - HudBatch::text_width(label, u))), r.y + 2.0f * u, u,
                   active ? kAmber : kWhite);
        }

        // 3. static status lines (+ constant " FPS  PHYS <hz>HZ" suffix of the FPS line)
        b.cached_fps_y_ = m;
        if (fps_split) {
            char suf_buf[48];
            char* sp = append_sv(suf_buf, " FPS  PHYS ");
            sp = append_ull(sp, static_cast<unsigned long long>(s.physics_hz));
            sp = append_sv(sp, "HZ");
            const std::string_view suf_sv{suf_buf, static_cast<std::size_t>(sp - suf_buf)};
            b.text(suf_sv, W - m - HudBatch::text_width(suf_sv, u), m, u, kDim);
        }
        {
            float y = m + 10.0f * u;
            for (const StatusLine& l : static_status_lines(s, L.status_compact)) {
                b.text(l.text, W - m - HudBatch::text_width(l.text, u), y, u, l.colour);
                y += 10.0f * u;
            }
        }

        // 4. static panel frames & fixed labels (score, chassis, tach)
        b.rect(L.score.x, L.score.y, L.score.w, L.score.h, kPanel);
        {
            const float cx = m;
            const float cy = m + 10.0f * u;
            b.text("TOTAL", cx, cy + 22.0f * u, u, kWhite);
            b.text("BEST", cx, cy + 31.0f * u, u, kDim);
            b.cached_total_num_x_ = cx + static_cast<float>(font::text_width("TOTAL ") + 1) * u;
            b.cached_best_num_x_ = cx + static_cast<float>(font::text_width("BEST  ") + 1) * u;
        }

        if (L.chassis.visible()) {
            const HudRect& c = L.chassis;
            b.rect(c.x, c.y, c.w, c.h, kPanel);
            b.text("LOAD", c.x + 4.0f * u, c.y + 2.0f * u, u, kDim);
            b.text("G", c.x + c.w - 4.0f * u - HudBatch::text_width("G", u), c.y + 2.0f * u, u, kDim);
            b.rect(c.x + 12.0f * u, c.y + 12.0f * u, 12.0f * u, 28.0f * u, kTrack);
            const float gs = 28.0f * u;
            const float gx = c.x + c.w - 4.0f * u - gs;
            const float gy = c.y + 12.0f * u;
            const float line = std::max(1.0f, std::floor(0.5f * u));
            b.rect(gx, gy, gs, gs, kTrack);
            b.rect(gx + 0.5f * gs - 0.5f * line, gy, line, gs, kPanel);
            b.rect(gx, gy + 0.5f * gs - 0.5f * line, gs, line, kPanel);
        }

        b.rect(L.tach.x, L.tach.y, L.tach.w, L.tach.h, kPanel);
        {
            const std::string_view mode =
                s.handbrake ? "HANDBRAKE" : (s.manual ? "13B-REW MANUAL" : "13B-REW  AUTO");
            b.text(mode, tcx - 0.5f * HudBatch::text_width(mode, u), tcy + 40.0f * u, u,
                   s.handbrake ? kRed : kDim);
            const float bw = 2.0f * R - 4.0f * u;
            const float bx = tcx - 0.5f * bw;
            const float by = tcy + 51.0f * u;
            b.rect(bx, by, bw, 3.0f * u, kTrack);
        }

        // 5. telemetry static backdrop & headers (at end of static section so toggling
        //    telemetry preserves the exact subsequence order of all base HUD vertices)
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
            static constexpr std::string_view kWheelNames[4] = {"FL", "FR", "RL", "RR"};
            for (std::size_t i = 0; i < 4; ++i) {
                b.text(kWheelNames[i], px, y, u, kWhite);
                b.rect(bar_x, y + u, bar_w, 5.0f * u, kTrack);
                y += 9.0f * u;
            }
        }

        b.static_end_ = b.vertex_;
        b.static_line_end_ = b.line_;
        b.static_revision_ = next_hud_revision();
    } else {
        // Static layout & vertices are already in place in `b.verts[pre_count_..static_end_)`.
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
    char buf[96];

    // ---- dynamic HUD widgets (small, fast, per-line cached) --------------------------------

    // 1. status FPS number (top-right; suffix " FPS  PHYS <hz>HZ" is cached in static HUD)
    if (fps_split) {
        const std::size_t suffix_pos = fps_sv.find(" FPS");
        const std::string_view fps_num = suffix_pos != std::string_view::npos
                                             ? fps_sv.substr(0, suffix_pos)
                                             : fps_sv;
        b.text(fps_num, W - m - static_cast<float>(fps_width_px) * u, b.cached_fps_y_, u, kDim);
    } else {
        b.text(fps_sv, W - m - static_cast<float>(fps_width_px) * u, b.cached_fps_y_, u, kDim);
    }

    // 2. drift score (top-left; slowly-changing TOTAL/BEST values drawn first so their line
    //    cache stays hit even when SLIP/combo digit counts change)
    {
        const float pw = L.score.w;
        const float cx = m;
        const float cy = m + 10.0f * u;
        {
            char* p = append_with_commas(buf, s.total);
            b.text({buf, static_cast<std::size_t>(p - buf)}, b.cached_total_num_x_, cy + 22.0f * u, u, kWhite);
        }
        {
            char* p = append_with_commas(buf, s.best);
            b.text({buf, static_cast<std::size_t>(p - buf)}, b.cached_best_num_x_, cy + 31.0f * u, u, kDim);
        }
        b.text(s.drifting ? "DRIFT!" : "DRIFT", m, m, u, s.drifting ? kAmber : kDim);
        const double slip = std::isfinite(s.slip_deg) ? s.slip_deg : 0.0;
        {
            char* p = append_sv(buf, "SLIP ");
            p = append_fixed0(p, static_cast<std::size_t>(buf + sizeof(buf) - p), std::min(std::abs(slip), 179.0));
            const std::string_view slip_sv{buf, static_cast<std::size_t>(p - buf)};
            b.text(slip_sv, L.score.x + pw - 4.0f * u - HudBatch::text_width(slip_sv, u), m, u,
                   s.drifting ? kWhite : kDim);
        }
        float bw = 0.0f;
        {
            char* p = append_with_commas(buf, s.combo);
            bw = b.text({buf, static_cast<std::size_t>(p - buf)}, cx, cy, 2.0f * u, kWhite);
        }
        {
            char* p = buf;
            *p++ = 'X';
            p = append_fixed1(p, static_cast<std::size_t>(buf + sizeof(buf) - p), s.multiplier);
            b.text({buf, static_cast<std::size_t>(p - buf)}, cx + bw + 4.0f * u, cy + 7.0f * u, u,
                   s.multiplier > 1.0 ? kAmber : kDim);
        }
        // Signed slip gauge: centre zero, fills toward the side the tail hangs out, 90 deg full.
        const float mw = pw - 6.0f * u;
        const float mid = cx + std::floor(0.5f * mw);
        const float half = static_cast<float>(std::clamp(std::abs(slip) / 90.0, 0.0, 1.0)) * 0.5f * mw;
        b.rect(cx, cy + 17.0f * u, mw, 2.0f * u, kTrack);
        b.rect(slip > 0.0 ? mid - half : mid, cy + 17.0f * u, half, 2.0f * u, s.drifting ? kAmber : kDim);
        b.rect(mid, cy + 16.0f * u, std::max(1.0f, std::floor(0.5f * u)), 4.0f * u, kWhite);
    }

    // 3. load pads and G-ball (above the tachometer)
    if (L.chassis.visible()) {
        const HudRect& c = L.chassis;
        const float body_w = 12.0f * u;
        const float body_h = 28.0f * u;
        const float bx = c.x + 12.0f * u;
        const float by = c.y + 12.0f * u;
        const float pad_w = 5.0f * u;
        const float pad_h = 8.0f * u;
        const std::array<std::array<float, 2>, 4> at{{{bx - pad_w - u, by + u},
                                                      {bx + body_w + u, by + u},
                                                      {bx - pad_w - u, by + body_h - pad_h - u},
                                                      {bx + body_w + u, by + body_h - pad_h - u}}};
        for (std::size_t i = 0; i < 4; ++i) {
            b.rect(at[i][0], at[i][1], pad_w, pad_h, load_colour(s.wheels[i].load_n, s.load_ref_n));
        }
        const float gs = 28.0f * u;
        const float gx = c.x + c.w - 4.0f * u - gs;
        const float gy = c.y + 12.0f * u;
        auto g = [](double v) { return std::isfinite(v) ? std::clamp(v / 1.2, -1.0, 1.0) : 0.0; };
        const double glat = g(s.accel_lat_g);
        const double glon = g(s.accel_long_g);
        const float ball = 4.0f * u;
        const float ox = static_cast<float>(glat) * 0.5f * (gs - ball);
        const float oy = static_cast<float>(glon) * 0.5f * (gs - ball);
        const double gmag_sq = glat * glat + glon * glon;
        b.rect(gx + 0.5f * (gs - ball) + ox, gy + 0.5f * (gs - ball) + oy, ball, ball,
               gmag_sq > 0.85 * 0.85 ? kAmber : kWhite);
    }

    // 4. tachometer + speed + gear + boost (bottom-right)
    {
        const float R = 40.0f * u;
        const float tcx = L.tach.x + R + 4.0f * u;
        const float tcy = L.tach.y + 4.0f * u + R;
        const double frac = std::clamp(s.rpm / s.rpm_max, 0.0, 1.0);
        const bool limiter = s.rpm > s.redline;
        const double t_pos = std::max(s.time_s, 0.0) * 8.0;
        const bool blink_on = (t_pos - std::floor(t_pos)) < 0.5;  // 8 Hz
        const auto& segs = tach_segments();
        HudVertex* const tv = b.append(static_cast<std::size_t>(kTachSegs) * 6u);
        for (int i = 0; i < kTachSegs; ++i) {
            const TachSegmentGeom& g = segs[static_cast<std::size_t>(i)];
            const float ri = R * g.ri_scale;
            const float ro = R * g.ro_scale;
            const double seg_rpm = static_cast<double>(g.t0) * s.rpm_max;
            const bool lit = static_cast<double>(g.t0) < frac;
            Rgba c = seg_rpm >= s.redline ? kRed : (seg_rpm >= s.redline - 1500.0 ? kAmber : kWhite);
            if (!lit) c = {c.r * 0.25f, c.g * 0.25f, c.b * 0.25f, 0.8f};
            if (limiter && lit && blink_on) c = kRed;
            const float x0 = tcx + g.c0 * ri, y0 = tcy - g.s0 * ri;
            const float x1 = tcx + g.c0 * ro, y1 = tcy - g.s0 * ro;
            const float x2 = tcx + g.c1 * ro, y2 = tcy - g.s1 * ro;
            const float x3 = tcx + g.c1 * ri, y3 = tcy - g.s1 * ri;
            HudVertex* v = tv + static_cast<std::size_t>(i) * 6u;
            v[0] = {x0, y0, c.r, c.g, c.b, c.a};
            v[1] = {x1, y1, c.r, c.g, c.b, c.a};
            v[2] = {x2, y2, c.r, c.g, c.b, c.a};
            v[3] = v[0];
            v[4] = v[2];
            v[5] = {x3, y3, c.r, c.g, c.b, c.a};
        }
        // Gear (big), rpm, speed, mode.
        std::string_view gear_sv;
        if (s.gear < 0) {
            gear_sv = "R";
        } else if (s.gear >= 0 && s.gear <= 9) {
            buf[0] = static_cast<char>('0' + s.gear);
            gear_sv = {buf, 1};
        } else {
            char* p = append_ull(buf, static_cast<unsigned long long>(s.gear));
            gear_sv = {buf, static_cast<std::size_t>(p - buf)};
        }
        const float gw = HudBatch::text_width(gear_sv, 4.0f * u);
        b.text(gear_sv, tcx - 0.5f * gw, tcy - 24.0f * u, 4.0f * u, limiter ? kRed : kWhite);

        {
            char* p = append_fixed0(buf, sizeof(buf), s.rpm);
            p = append_sv(p, " RPM");
            const std::string_view rpm_sv{buf, static_cast<std::size_t>(p - buf)};
            b.text(rpm_sv, tcx - 0.5f * HudBatch::text_width(rpm_sv, u), tcy + 8.0f * u, u, kDim);
        }
        {
            char* p = append_fixed0(buf, sizeof(buf), s.speed_kmh);
            const std::string_view spd_sv{buf, static_cast<std::size_t>(p - buf)};
            const float sw = HudBatch::text_width(spd_sv, 2.0f * u);
            const float kw = HudBatch::text_width("KM/H", u);
            const float sx = tcx - 0.5f * (sw + 3.0f * u + kw);
            b.text(spd_sv, sx, tcy + 22.0f * u, 2.0f * u, kWhite);
            b.text("KM/H", sx + sw + 3.0f * u, tcy + 29.0f * u, u, kDim);
        }
        // Sequential twin-turbo boost bar fill (mode label is cached in static HUD).
        const float bw = 2.0f * R - 4.0f * u;
        const float bx = tcx - 0.5f * bw;
        const float by = tcy + 51.0f * u;
        const float bfill = static_cast<float>(std::clamp(s.boost, 0.0, 1.0));
        b.rect(bx, by, bw * bfill, 3.0f * u, bfill > 0.80f ? kAmber : kCyan);
    }

    // 5. centre banner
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

    // 6. telemetry dynamic readouts (appended at end so base HUD vertex subsequence is preserved)
    if (L.telemetry.visible()) {
        const float pw = L.telemetry.w;
        const float px = m;
        const float bar_x = px + 42.0f * u;
        const float bar_w = 32.0f * u;
        const float right = px + pw - 6.0f * u;
        float y = L.telemetry.y + 21.0f * u;
        for (std::size_t i = 0; i < s.wheels.size(); ++i) {
            const HudWheel& wh = s.wheels[i];
            {
                char* p = append_fixed1(buf, sizeof(buf), std::clamp(wh.load_n / 1000.0, 0.0, 99.9));
                b.text({buf, static_cast<std::size_t>(p - buf)}, px + 16.0f * u, y, u, kWhite);
            }
            const float use = static_cast<float>(std::clamp(wh.utilization, 0.0, 1.0));
            const Rgba bc = wh.combined_slip > 1.0 ? kRed : (use > 0.85f ? kAmber : kCyan);
            b.rect(bar_x, y + u, bar_w * use, 5.0f * u, bc);
            {
                const double deg = std::min(std::abs(wh.slip_angle) * 57.29577951308232, 99.0);
                char* p = append_fixed0(buf, sizeof(buf), deg);
                const std::string_view sl{buf, static_cast<std::size_t>(p - buf)};
                b.text(sl, right - HudBatch::text_width(sl, u), y, u,
                       wh.combined_slip > 1.0 ? kRed : kWhite);
            }
            y += 9.0f * u;
        }
        y += 2.0f * u;
        {
            char* p = append_sv(buf, "LSD ");
            p = append_fixed0(p, static_cast<std::size_t>(buf + sizeof(buf) - p), std::abs(s.diff_lock_nm));
            p = append_sv(p, " NM");
            b.text({buf, static_cast<std::size_t>(p - buf)}, px, y, u, kWhite);
        }
        y += 9.0f * u;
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
            b.text({buf, static_cast<std::size_t>(p - buf)}, px, y, u, counter ? kAmber : kWhite);
        }
    }

    // 7. pause panel: dims the scene, says how to resume
    if (L.pause.visible()) {
        b.rect(0, 0, W, H, {0.0f, 0.0f, 0.0f, 0.35f});
        const HudRect& r = L.pause;
        b.rect(r.x, r.y, r.w, r.h, kPanel);
        const float big = r.w >= HudBatch::text_width("PAUSED", 4.0f * u) + 4.0f * u ? 4.0f * u : 2.0f * u;
        const std::string_view t = "PAUSED";
        b.text(t, std::floor(r.x + 0.5f * (r.w - HudBatch::text_width(t, big))), r.y + 4.0f * u, big, kWhite);
        const std::string_view resume = "P / ESC TO RESUME";
        b.text(resume, std::floor(r.x + 0.5f * (r.w - HudBatch::text_width(resume, u))), r.y + 37.0f * u, u,
               kAmber);
        const std::string_view more = "R RESET  CMD+Q QUIT";
        b.text(more, std::floor(r.x + 0.5f * (r.w - HudBatch::text_width(more, u))), r.y + 46.0f * u, u, kDim);
    }

    b.end_frame();
    return L;
}

HudLayout build_hud(HudBatch& b, const HudState& s, std::uint32_t w, std::uint32_t h) {
    return build_hud_cached(b, s, w, h);
}

}  // namespace gfx
