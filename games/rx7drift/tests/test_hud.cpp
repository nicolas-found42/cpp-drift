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
