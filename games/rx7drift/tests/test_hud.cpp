// (8) HUD layout and indicator behaviour, built headlessly from the quad batch.
#include <cstring>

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
    // The panel sits below the score panel, above the tachometer region; at 1280x720 u == 2.
    const float panel_top = 12.0f + 54.0f * 2.0f;
    const float panel_bottom = panel_top + 76.0f * 2.0f;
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
    const float panel_top = 12.0f + 54.0f * 2.0f;
    const float panel_bottom = panel_top + 76.0f * 2.0f;
    CHECK(!batch_has_colour(build(s), kAmber.r, kAmber.g, kAmber.b, panel_top, panel_bottom));

    // The same signs going forward are opposite lock.
    s.gear = 2;
    s.forward_speed = 9.0;
    CHECK(batch_has_colour(build(s), kAmber.r, kAmber.g, kAmber.b, panel_top, panel_bottom));
}
