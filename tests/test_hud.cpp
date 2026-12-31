// (8) HUD layout and indicator behaviour, built headlessly from the quad batch.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "hud.hpp"
#include "testing.hpp"

namespace {

bool same_batch(const gfx::HudBatch& a, const gfx::HudBatch& b) {
    return a.verts.size() == b.verts.size() &&
           std::memcmp(a.verts.data(), b.verts.data(), a.verts.size() * sizeof(gfx::HudVertex)) == 0;
}

gfx::HudBatch build(const gfx::HudState& s) {
    gfx::HudBatch b;
    gfx::build_hud(b, s, 1280, 720);
    return b;
}

}  // namespace

TEST_CASE(hud, generated_atlas_has_glyphs_icons_white_texel_and_material_tile) {
    std::vector<std::uint8_t> rgba;
    REQUIRE(gfx::hud_atlas::decode_atlas(rgba));
    const std::size_t w = static_cast<std::size_t>(gfx::hud_atlas::kAtlasWidth);
    const std::size_t h = static_cast<std::size_t>(gfx::hud_atlas::kAtlasHeight);
    REQUIRE(rgba.size() == w * h * 4u);
    auto alpha = [&](std::size_t x, std::size_t y) { return rgba[(y * w + x) * 4u + 3u]; };
    // Untextured geometry samples the reserved solid white block.
    CHECK(alpha(2, 2) == 255u);
    // The display and mono faces cover ASCII; the serif face covers the Japanese accents.
    for (const char ch : {'A', 'Z', '0', '9', '[', '/', '%'}) {
        const auto* g = gfx::hud_atlas::find(gfx::hud_atlas::Face::Display, static_cast<std::uint32_t>(ch));
        REQUIRE(g != nullptr);
        CHECK(g->advance > 0.0f);
        CHECK(g->u1 > g->u0 && g->v1 > g->v0);
        const auto x0 = static_cast<std::size_t>(g->u0 * static_cast<float>(w));
        const auto y0 = static_cast<std::size_t>(g->v0 * static_cast<float>(h));
        const auto x1 = std::min(w, static_cast<std::size_t>(g->u1 * static_cast<float>(w)) + 1u);
        const auto y1 = std::min(h, static_cast<std::size_t>(g->v1 * static_cast<float>(h)) + 1u);
        int peak = 0;
        for (std::size_t y = y0; y < y1; ++y) {
            for (std::size_t x = x0; x < x1; ++x) peak = std::max(peak, static_cast<int>(alpha(x, y)));
        }
        CHECK_MSG(peak > 180, "glyph %c has no solid SDF core", ch);
    }
    const auto* jp = gfx::hud_atlas::find(gfx::hud_atlas::Face::Serif, 0x6771u);  // 東
    REQUIRE(jp != nullptr);
    CHECK(jp->width > 0.5f && jp->height > 0.5f);
    // The MaterialCraft graphite tile sits at the bottom-right and is opaque with subtle contrast.
    const std::size_t mx = w - static_cast<std::size_t>(gfx::hud_atlas::kMaterialSize);
    const std::size_t my = h - static_cast<std::size_t>(gfx::hud_atlas::kMaterialSize);
    int lo = 255, hi = 0;
    for (std::size_t y = my; y < h; ++y) {
        for (std::size_t x = mx; x < w; ++x) {
            CHECK(alpha(x, y) == 255u);
            const int v = rgba[(y * w + x) * 4u];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    }
    CHECK(hi - lo >= 4);
    CHECK(lo >= 170);
    CHECK(hi <= 255);
}

TEST_CASE(hud, over_redline_tach_blinks_over_time_at_a_steady_frame_rate) {
    for (const double fps : {60.0, 120.0, 59.0}) {
        gfx::HudState s{};
        s.rpm = 8300.0;
        s.redline = 8000.0;
        s.fps = fps;
        s.time_s = 1.0;
        const gfx::HudBatch on = build(s);
        s.time_s = 1.0 + 1.0 / 16.0;  // half of the 8 Hz period
        const gfx::HudBatch off = build(s);
        s.time_s = 1.0 + 1.0 / 8.0;   // one full period later
        const gfx::HudBatch on_again = build(s);
        CHECK_MSG(!same_batch(on, off), "tach did not blink at %.0f fps", fps);
        CHECK_MSG(same_batch(on, on_again), "blink period drifted at %.0f fps", fps);
    }

    // Below redline nothing blinks.
    gfx::HudState calm{};
    calm.rpm = 6000.0;
    calm.fps = 120.0;
    calm.time_s = 1.0;
    const gfx::HudBatch a = build(calm);
    calm.time_s = 1.0 + 1.0 / 16.0;
    CHECK(same_batch(a, build(calm)));
}

namespace {

bool batch_has_colour(const gfx::HudBatch& b, float r, float g, float bl, float y_min, float y_max) {
    for (const gfx::HudVertex& v : b.verts) {
        if (v.r == r && v.g == g && v.b == bl && v.a == 1.0f && v.y >= y_min && v.y <= y_max) {
            return true;
        }
    }
    return false;
}

gfx::HudState drifting_state() {
    gfx::HudState s{};
    s.rpm = 6500.0;
    s.fps = 120.0;
    s.time_s = 1.0;
    s.wheels = {{{3100.0, 0.55, 0.6, 0.04},
                 {2600.0, 0.50, 0.5, 0.05},
                 {3900.0, 1.00, 1.6, 0.52},
                 {3300.0, 1.00, 1.4, 0.49}}};
    s.diff_lock_nm = -180.0;
    s.steer_angle = -0.21;
    s.yaw_rate = 0.8;
    s.forward_speed = 9.0;
    return s;
}

}  // namespace

TEST_CASE(hud, telemetry_panel_draws_only_when_toggled_and_leaves_the_rest_alone) {
    gfx::HudState s = drifting_state();
    const gfx::HudBatch off = build(s);
    gfx::HudState plain{};
    plain.rpm = s.rpm;
    plain.fps = s.fps;
    plain.time_s = s.time_s;
    plain.wheels = s.wheels;  // tyre loads also feed the always-on load pads
    CHECK_MSG(same_batch(off, build(plain)), "telemetry data changed the HUD while hidden");

    s.show_telemetry = true;
    const gfx::HudBatch on = build(s);
    CHECK(on.verts.size() > off.verts.size());

    // Every quad of the hidden HUD is still drawn, in order, around the inserted panel. With
    // help on, the help block moves down (or hides) to stay clear of the panel, so compare
    // with help off.
    s.show_help = false;
    gfx::HudState s_off = s;
    s_off.show_telemetry = false;
    const gfx::HudBatch on_nohelp = build(s);
    const gfx::HudBatch off_nohelp = build(s_off);
    std::size_t matched = 0;
    for (std::size_t i = 0, j = 0; i < off_nohelp.verts.size() && j < on_nohelp.verts.size(); ++j) {
        if (std::memcmp(&off_nohelp.verts[i], &on_nohelp.verts[j], sizeof(gfx::HudVertex)) == 0) {
            ++i;
            ++matched;
        }
    }
    CHECK_MSG(matched == off_nohelp.verts.size(), "panel displaced %zu of %zu base vertices",
              off_nohelp.verts.size() - matched, off_nohelp.verts.size());
}

TEST_CASE(hud, telemetry_flags_sliding_tyres_and_countersteer) {
    constexpr gfx::Rgba kRed{1.0f, 0.18f, 0.12f, 1.0f};
    constexpr gfx::Rgba kAmber{1.0f, 0.70f, 0.12f, 1.0f};
    gfx::HudState s = drifting_state();
    s.show_help = false;
    s.show_telemetry = true;
    const gfx::HudRect panel = gfx::hud_layout(s, 1280, 720).telemetry;
    REQUIRE(panel.visible());
    const float panel_top = panel.y;
    const float panel_bottom = panel.y + panel.h;
    const gfx::HudBatch sliding = build(s);
    CHECK(batch_has_colour(sliding, kRed.r, kRed.g, kRed.b, panel_top, panel_bottom));
    CHECK(batch_has_colour(sliding, kAmber.r, kAmber.g, kAmber.b, panel_top, panel_bottom));

    // Gripping tyres steered into the turn: nothing red or amber in the panel.
    for (gfx::HudWheel& w : s.wheels) {
        w.utilization = 0.4;
        w.combined_slip = 0.4;
    }
    s.steer_angle = 0.21;
    const gfx::HudBatch gripping = build(s);
    CHECK(!batch_has_colour(gripping, kRed.r, kRed.g, kRed.b, panel_top, panel_bottom));
    CHECK(!batch_has_colour(gripping, kAmber.r, kAmber.g, kAmber.b, panel_top, panel_bottom));
}

TEST_CASE(hud, telemetry_does_not_call_a_reverse_turn_countersteer) {
    constexpr gfx::Rgba kAmber{1.0f, 0.70f, 0.12f, 1.0f};
    gfx::HudState s = drifting_state();
    s.show_help = false;
    s.show_telemetry = true;
    for (gfx::HudWheel& w : s.wheels) {
        w.utilization = 0.4;
        w.combined_slip = 0.4;
    }
    // Backing up with full left lock yaws the car clockwise (measured: steer +0.72 rad,
    // yaw rate -0.48 rad/s at -6 m/s).
    s.gear = -1;
    s.steer_angle = 0.72;
    s.yaw_rate = -0.48;
    s.forward_speed = -6.0;
    const gfx::HudRect panel = gfx::hud_layout(s, 1280, 720).telemetry;
    const float panel_top = panel.y;
    const float panel_bottom = panel.y + panel.h;
    CHECK(!batch_has_colour(build(s), kAmber.r, kAmber.g, kAmber.b, panel_top, panel_bottom));

    // The same signs going forward are opposite lock.
    s.gear = 2;
    s.forward_speed = 9.0;
    CHECK(batch_has_colour(build(s), kAmber.r, kAmber.g, kAmber.b, panel_top, panel_bottom));
}

namespace {

gfx::HudState busiest_state() {
    gfx::HudState s = drifting_state();
    s.show_telemetry = true;
    s.show_help = true;
    s.drifting = true;
    s.near_pillar = true;
    s.combo = 123456.0;
    s.multiplier = 4.5;
    s.links = 12;
    s.floor_changes = 3;
    s.total = 9876543.0;
    s.best = 123456.0;
    s.slip_deg = -47.0;
    s.assist = true;
    s.muted = true;
    s.controller = true;
    s.handbrake = true;
    s.speed_kmh = 188.0;
    s.rpm = 8800.0;
    s.gear = 5;
    s.accel_lat_g = 2.0;
    s.accel_long_g = -2.0;
    s.paint_name = "COMPETITION YELLOW";
    s.floor_code = "B2F";
    s.on_ramp = true;
    return s;
}

constexpr std::pair<std::uint32_t, std::uint32_t> kSizes[] = {
    {320, 200},   {400, 300},   {560, 900},   {640, 360},   {720, 1280},  {800, 600},
    {1024, 768},  {1280, 720},  {1366, 768},  {1440, 900},  {1920, 1080}, {2560, 1440},
    {2880, 1800}, {3840, 2160}, {1200, 400},  {330, 1000},  {5120, 2880},
};

bool inside(const gfx::HudRect& r, float W, float H) {
    return !r.visible() || (r.x >= 0.0f && r.y >= 0.0f && r.x + r.w <= W && r.y + r.h <= H);
}

bool encloses(const gfx::HudRect& outer, const gfx::HudRect& inner) {
    return inner.visible() && outer.contains(inner.x, inner.y) &&
           inner.x + inner.w <= outer.x + outer.w && inner.y + inner.h <= outer.y + outer.h;
}

}  // namespace

TEST_CASE(hud, every_panel_stays_on_screen_and_clear_of_the_others_at_every_size) {
    std::vector<gfx::HudState> states{gfx::HudState{}, drifting_state(), busiest_state()};
    gfx::HudState paused = busiest_state();
    paused.paused = true;
    states.push_back(paused);
    gfx::HudState banked{};
    banked.banked = 4321.0;
    banked.banked_age = 0.5;
    states.push_back(banked);
    gfx::HudState crash = busiest_state();
    crash.impact_flash = 0.9;
    states.push_back(crash);
    for (const auto& [w, h] : kSizes) {
        const float W = static_cast<float>(w);
        const float H = static_cast<float>(h);
        for (std::size_t si = 0; si < states.size(); ++si) {
            for (const bool tele : {false, true}) {
                gfx::HudState s = states[si];
                s.show_telemetry = tele;
                gfx::HudBatch b;
                const gfx::HudLayout L = gfx::build_hud(b, s, w, h);
                const std::vector<gfx::HudRect> panels = L.panels();
                for (std::size_t i = 0; i < panels.size(); ++i) {
                    CHECK_MSG(inside(panels[i], W, H), "%ux%u state %zu: panel %zu off screen", w, h, si, i);
                    for (std::size_t j = i + 1; j < panels.size(); ++j) {
                        CHECK_MSG(!panels[i].overlaps(panels[j]), "%ux%u state %zu tele %d: panels %zu and %zu overlap",
                                  w, h, si, tele ? 1 : 0, i, j);
                    }
                }
                CHECK_MSG(inside(L.pause, W, H), "%ux%u: pause panel off screen", w, h);
                for (const gfx::HudVertex& v : b.verts) {
                    if (!(v.x >= 0.0f && v.y >= 0.0f && v.x <= W && v.y <= H)) {
                        CHECK_MSG(false, "%ux%u state %zu: vertex (%.1f, %.1f) off screen", w, h, si,
                                  static_cast<double>(v.x), static_cast<double>(v.y));
                        break;
                    }
                }
                // The things a driver needs are always there.
                CHECK(L.score.visible());
                CHECK(L.tach.visible());
                CHECK(L.status.visible());
                CHECK(encloses(L.score, L.slip));
                CHECK(encloses(L.tach, L.chassis));
                if (s.show_help) CHECK(L.help.visible());
                for (const gfx::HudRect& r : L.buttons) CHECK(r.visible());
            }
        }
    }
}

TEST_CASE(hud, the_banner_and_load_panel_show_on_ordinary_windows) {
    for (const auto& [w, h] : {std::pair<std::uint32_t, std::uint32_t>{1280, 720}, {1920, 1080}, {2880, 1800},
                               {800, 600}}) {
        const gfx::HudLayout L = gfx::hud_layout(busiest_state(), w, h);
        CHECK_MSG(L.banner.visible(), "%ux%u: no drift banner", w, h);
        CHECK_MSG(L.chassis.visible(), "%ux%u: no load panel", w, h);
        CHECK_MSG(L.help.visible(), "%ux%u: no help", w, h);
    }
}

TEST_CASE(hud, static_dial_and_switches_refresh_without_rebuilding_for_speed) {
    gfx::HudState s{};
    auto cached = build(s);
    auto revision = cached.static_revision();
    s.speed_kmh = 108;
    s.rpm = 5200;
    gfx::build_hud_cached(cached, s, 1280, 720);
    CHECK(cached.static_revision() == revision);
    CHECK(same_batch(cached, build(s)));

    auto check_refresh = [&] {
        gfx::build_hud_cached(cached, s, 1280, 720);
        CHECK(cached.static_revision() != revision);
        CHECK(same_batch(cached, build(s)));
        revision = cached.static_revision();
    };
    s.redline = 7300;
    check_refresh();
    s.rpm_max = 10000;
    check_refresh();
    s.hovered = gfx::HudButton::Camera;
    check_refresh();
    s.hovered = gfx::HudButton::None;
    check_refresh();
}

TEST_CASE(hud, pause_ticket_captures_clicks_even_when_it_covers_the_switches) {
    using Button = gfx::HudButton;
    gfx::HudState s{};
    s.paused = true;
    constexpr Button actions[]{Button::Pause, Button::Reset, Button::NextFloor, Button::Controls,
                               Button::Telemetry, Button::Mute};
    for (const auto& [w, h] : kSizes) {
        const auto layout = gfx::hud_layout(s, w, h);
        const auto& r = layout.pause;
        const float u = std::min({layout.u, r.w / 334.0f, r.h / 168.0f});
        for (std::size_t i = 0; i < std::size(actions); ++i) {
            const float y = r.y + (78.0f + 14.5f * static_cast<float>(i)) * u;
            CHECK(gfx::hud_hit(layout, r.x + 75.0f * u, y) == actions[i]);
            CHECK(gfx::hud_hit(layout, r.x + 215.0f * u, y) == Button::None);
        }
        const auto& reset = layout.buttons[1];
        CHECK(gfx::hud_hit(layout, reset.x + reset.w / 2, reset.y + reset.h / 2) == Button::None);
    }
}

TEST_CASE(hud, banner_says_what_the_drift_is_doing) {
    gfx::HudState s{};
    CHECK(gfx::hud_layout(s, 1280, 720).banner_title.empty());
    s.drifting = true;
    s.combo = 1500.0;
    s.multiplier = 2.0;
    gfx::HudLayout L = gfx::hud_layout(s, 1280, 720);
    CHECK(L.banner_title == "DRIFT!");
    CHECK(L.banner_line == "+1,500 X2.0");
    s.near_pillar = true;
    s.links = 3;
    L = gfx::hud_layout(s, 1280, 720);
    CHECK(L.banner_title == "PILLAR CLIP!");
    CHECK(L.banner_line == "+1,500 X2.0  3 LINKED");
    s.floor_changes = 2;
    L = gfx::hud_layout(s, 1280, 720);
    CHECK(L.banner_line == "+1,500 X2.0  3 LINKED +2F");
    s.circling = true;
    L = gfx::hud_layout(s, 1280, 720);
    CHECK(L.banner_title == "CIRCLING!");
    s.zigzagging = true;
    L = gfx::hud_layout(s, 1280, 720);
    CHECK(L.banner_title == "ZIG-ZAG!");
    s.zigzagging = false;
    s.circling = false;
    s.floor_changes = 0;
    s.near_pillar = false;
    s.scraping = true;
    CHECK(gfx::hud_layout(s, 1280, 720).banner_title == "SCRAPING");
    s.drifting = false;
    s.scraping = false;
    CHECK(gfx::hud_layout(s, 1280, 720).banner_title == "LINK IT");
    s.combo = 0.0;
    s.banked = 1500.0;
    s.banked_age = 0.3;
    L = gfx::hud_layout(s, 1280, 720);
    CHECK(L.banner_title == "+1,500");
    CHECK(L.banner_line == "BANKED");
    s.banked_age = 2.0;
    CHECK(gfx::hud_layout(s, 1280, 720).banner_title.empty());
    s.impact_flash = 0.9;
    CHECK(gfx::hud_layout(s, 1280, 720).banner_title == "CRASH!");
    s.paused = true;
    CHECK(!gfx::hud_layout(s, 1280, 720).banner.visible());
}

TEST_CASE(hud, buttons_hit_test_in_drawable_pixels) {
    const gfx::HudLayout L = gfx::hud_layout(gfx::HudState{}, 2560, 1440);
    for (std::size_t i = 0; i < L.buttons.size(); ++i) {
        const gfx::HudRect& r = L.buttons[i];
        CHECK(gfx::hud_hit(L, r.x + 0.5f * r.w, r.y + 0.5f * r.h) == static_cast<gfx::HudButton>(i));
        CHECK(gfx::hud_hit(L, r.x + 1.0f, r.y + 1.0f) == static_cast<gfx::HudButton>(i));
    }
    // Between buttons, on the score panel and in the middle of the screen nothing is hit.
    const gfx::HudRect& a = L.buttons[0];
    CHECK(gfx::hud_hit(L, a.x + a.w + 1.0f, a.y + 0.5f * a.h) == gfx::HudButton::None);
    CHECK(gfx::hud_hit(L, L.score.x + 10.0f, L.score.y + 10.0f) == gfx::HudButton::None);
    CHECK(gfx::hud_hit(L, 1280.0f, 720.0f) == gfx::HudButton::None);
    // A HiDPI window: the same click in points lands on the same button once scaled by 2.
    const gfx::HudLayout half = gfx::hud_layout(gfx::HudState{}, 1280, 720);
    const gfx::HudRect& reset = half.buttons[static_cast<std::size_t>(gfx::HudButton::Reset)];
    CHECK(gfx::hud_hit(half, reset.x + 3.0f, reset.y + 3.0f) == gfx::HudButton::Reset);
    CHECK(gfx::hud_hit(gfx::HudLayout{}, 10.0f, 10.0f) == gfx::HudButton::None);
}

TEST_CASE(hud, no_audio_device_reads_audio_off_not_muted) {
    constexpr gfx::Rgba kRed{1.0f, 0.18f, 0.12f, 1.0f};
    gfx::HudState s{};
    s.show_help = false;
    const gfx::HudRect status = gfx::hud_layout(s, 1280, 720).status;
    s.audio_available = false;
    const gfx::HudLayout off = gfx::hud_layout(s, 1280, 720);
    s.audio_available = true;
    s.muted = true;
    const gfx::HudLayout muted = gfx::hud_layout(s, 1280, 720);
    // Both add one red status line, but they are different words ("AUDIO OFF" is wider).
    CHECK(off.status.h > status.h);
    CHECK(off.status.h == muted.status.h);
    gfx::HudBatch bo;
    gfx::HudBatch bm;
    s.muted = false;
    s.audio_available = false;
    gfx::build_hud(bo, s, 1280, 720);
    s.audio_available = true;
    s.muted = true;
    gfx::build_hud(bm, s, 1280, 720);
    CHECK(!same_batch(bo, bm));
    CHECK(batch_has_colour(bo, kRed.r, kRed.g, kRed.b, off.status.y, off.status.y + off.status.h));
    // The mute button reads UNMUTE only when muted.
    CHECK(gfx::HudBatch::text_width("UNMUTE", 1.0f) > gfx::HudBatch::text_width("MUTE", 1.0f));
}

TEST_CASE(hud, the_level_name_shows_and_folds_onto_the_camera_line_when_short) {
    gfx::HudState s{};
    s.show_help = false;
    s.level_name = "";
    const gfx::HudLayout none = gfx::hud_layout(s, 1280, 720);
    s.level_name = "ROOF DECK";
    const gfx::HudLayout deck = gfx::hud_layout(s, 1280, 720);
    // The busiest status panel only just fits beside the tachometer in a 320x200 window.
    gfx::HudState busy = busiest_state();
    busy.level_name = "";
    const gfx::HudLayout none_tiny = gfx::hud_layout(busy, 320, 200);
    busy.level_name = "ROOF DECK";
    const gfx::HudLayout deck_tiny = gfx::hud_layout(busy, 320, 200);
    // Room to spare: a line of its own.
    CHECK(!deck.status_compact);
    CHECK(deck.status.h > none.status.h);
    // Too short for the extra line beside the tachometer: same height, a wider camera line.
    CHECK(deck_tiny.status_compact);
    CHECK(deck_tiny.status.h == none_tiny.status.h);
    CHECK(deck_tiny.status.w > none_tiny.status.w);
    CHECK(!deck_tiny.status.overlaps(deck_tiny.tach));
    // Each level draws different text.
    gfx::HudBatch b2;
    gfx::HudBatch bd;
    for (const auto& [w, h] : {std::pair<std::uint32_t, std::uint32_t>{1280, 720}, {320, 200}}) {
        busy.level_name = "B2 GARAGE";
        gfx::build_hud(b2, busy, w, h);
        busy.level_name = "ROOF DECK";
        gfx::build_hud(bd, busy, w, h);
        CHECK_MSG(!same_batch(b2, bd), "%ux%u: level name not drawn", w, h);
    }
}

TEST_CASE(hud, slip_gauge_fills_toward_the_tail) {
    constexpr gfx::Rgba kAmber{1.0f, 0.70f, 0.12f, 1.0f};
    auto amber_span = [&](double slip) {
        gfx::HudState s{};
        s.show_help = false;
        s.drifting = true;
        s.slip_deg = slip;
        gfx::HudBatch b;
        const gfx::HudLayout L = gfx::build_hud(b, s, 1280, 720);
        float lo = 1e9f;
        float hi = -1e9f;
        const gfx::HudRect& g = L.slip;
        REQUIRE(g.visible());
        for (const gfx::HudVertex& v : b.verts) {
            if (v.r == kAmber.r && v.g == kAmber.g && v.b == kAmber.b && v.y >= g.y - 0.5f &&
                v.y <= g.y + g.h + 0.5f) {
                lo = std::min(lo, v.x);
                hi = std::max(hi, v.x);
            }
        }
        const float mid = g.x + std::floor(0.5f * g.w);
        return std::pair<float, float>{lo - mid, hi - mid};
    };
    const auto [l_lo, l_hi] = amber_span(45.0);   // velocity left of the nose: tail out left
    const auto [r_lo, r_hi] = amber_span(-45.0);  // tail out right
    CHECK(l_hi <= 0.5f && l_lo < -10.0f);
    CHECK(r_lo >= -0.5f && r_hi > 10.0f);
    CHECK_NEAR(static_cast<double>(l_hi - l_lo), static_cast<double>(r_hi - r_lo), 0.01);
    const auto [f_lo, f_hi] = amber_span(-90.0);
    CHECK(f_hi - f_lo > (r_hi - r_lo) * 1.9f);
    const auto [n_lo, n_hi] = amber_span(std::nan(""));  // a NaN slip draws an empty gauge
    CHECK(n_hi - n_lo < 1.0f);
}

TEST_CASE(hud, session_best_survives_a_reset_and_rises_with_the_running_combo) {
    double best = 0.0;
    best = gfx::session_best(best, 0.0, 800.0);  // live: the running combo already counts
    CHECK(best == 800.0);
    best = gfx::session_best(best, 1200.0, 0.0);  // banked
    CHECK(best == 1200.0);
    best = gfx::session_best(best, 0.0, 0.0);  // R resets the sim's best_combo to zero
    CHECK(best == 1200.0);
    best = gfx::session_best(best, 0.0, 300.0);
    CHECK(best == 1200.0);
    CHECK(gfx::session_best(std::nan(""), std::nan(""), 5.0) == 5.0);
    CHECK(gfx::session_best(-4.0, -1.0, -2.0) == 0.0);
}

TEST_CASE(hud, pickup_and_gate_banners_stay_clear_of_all_panels) {
    auto check_clear = [](const gfx::HudState& s, std::uint32_t w, std::uint32_t h) {
        gfx::HudBatch b;
        const gfx::HudLayout L = gfx::build_hud(b, s, w, h);
        const auto panels = L.panels();
        for (std::size_t i = 0; i < panels.size(); ++i) {
            if (!panels[i].visible()) continue;
            CHECK(panels[i].x >= -0.5f && panels[i].y >= -0.5f);
            CHECK(panels[i].x + panels[i].w <= static_cast<float>(w) + 0.5f);
            CHECK(panels[i].y + panels[i].h <= static_cast<float>(h) + 0.5f);
            for (std::size_t j = i + 1; j < panels.size(); ++j) {
                CHECK(!panels[i].overlaps(panels[j]));
            }
        }
        return L;
    };

    gfx::HudState base{};
    base.level_name = "ROOF DECK";
    base.floor_code = "RF";
    base.pickups_total = 4;
    base.pickups_collected = 2;
    base.combo = 3200.0;
    base.multiplier = 3.0;
    base.drifting = true;

    // 1) In-progress floor pickups
    const gfx::HudLayout l_prog = check_clear(base, 1280, 720);
    CHECK(l_prog.status.visible());
    check_clear(base, 640, 360);

    // 2) Gate unlocked banner
    gfx::HudState open = base;
    open.pickups_collected = 4;
    open.gate_open = true;
    open.pickup_age = 0.3;
    const gfx::HudLayout l_open = check_clear(open, 1280, 720);
    CHECK(l_open.banner_title == "GATE OPEN!");
    CHECK(l_open.banner_line == "HIT RAMP TO BANK");

    // 3) Gate banked banner
    gfx::HudState banked = base;
    banked.pickups_collected = 0;
    banked.gate_banked = 14500.0;
    banked.gate_banked_age = 0.4;
    const gfx::HudLayout l_bank = check_clear(banked, 1280, 720);
    CHECK(l_bank.banner_title == "GATE BANKED!");

    // 4) Early ramp penalty banner
    gfx::HudState early = base;
    early.early_ramp_age = 0.2;
    const gfx::HudLayout l_early = check_clear(early, 1280, 720);
    CHECK(l_early.banner_title == "EARLY RAMP -50%");
}

TEST_CASE(hud, run_results_are_distinct_from_pause_and_refresh_cached_ticket) {
    gfx::HudState s{};
    const auto live = build(s);
    s.planning = true;
    CHECK(!same_batch(build(s), live));
    s.planning = false;
    s.paused = true;
    const auto pause = build(s);
    gfx::HudBatch batch;
    for (const auto result : {gfx::RunEnd::Crash, gfx::RunEnd::Finish, gfx::RunEnd::NoRoute}) {
        s.run_end = result;
        gfx::build_hud(batch, s, 1280, 720);
        CHECK(!same_batch(batch, pause));
        CHECK(same_batch(batch, build(s)));
    }
}
