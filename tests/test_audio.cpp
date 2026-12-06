// (11) The engine / tyre / impact synthesizer, rendered offline without an audio device.
#include <cmath>
#include <limits>
#include <vector>

#include "synth.hpp"
#include "testing.hpp"

namespace {

constexpr float kRate = 48000.0f;

std::vector<float> render(sfx::Synth& s, float seconds, int channels = 2) {
    const int frames = static_cast<int>(seconds * kRate);
    std::vector<float> out(static_cast<std::size_t>(frames * channels), 0.5f);
    for (int done = 0; done < frames; done += 512) {
        const int n = std::min(512, frames - done);
        s.render(out.data() + static_cast<std::ptrdiff_t>(done) * channels, n, channels);
    }
    return out;
}

double rms(const std::vector<float>& v, std::size_t first = 0, std::size_t stride = 1, std::size_t offset = 0) {
    double sum = 0.0;
    std::size_t n = 0;
    for (std::size_t i = first + offset; i < v.size(); i += stride) {
        sum += static_cast<double>(v[i]) * v[i];
        ++n;
    }
    return n > 0 ? std::sqrt(sum / static_cast<double>(n)) : 0.0;
}

bool all_finite_and_bounded(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x) || std::abs(x) > 1.0f) return false;
    }
    return true;
}

}  // namespace

TEST_CASE(audio, a_revving_engine_is_audible_finite_and_inside_full_scale) {
    sfx::Synth s(kRate);
    s.set_engine(6500.0f, 1.0f, true, 1.0f);
    s.set_tires(1.0f, 1.0f);
    s.set_motion(40.0f, 2.0f);
    s.trigger_impact(1.0f);
    const auto out = render(s, 1.0f);
    CHECK(all_finite_and_bounded(out));
    CHECK_MSG(rms(out) > 0.05, "rms %f", rms(out));
}

TEST_CASE(audio, the_same_inputs_render_the_same_samples) {
    sfx::Synth a(kRate);
    sfx::Synth b(kRate);
    for (sfx::Synth* s : {&a, &b}) {
        s->set_engine(4200.0f, 0.7f, false, 0.4f);
        s->set_tires(0.6f, 0.3f);
        s->set_motion(20.0f, -1.0f);
    }
    CHECK(render(a, 0.5f) == render(b, 0.5f));
}

TEST_CASE(audio, mute_and_suspend_land_on_exact_silence_and_come_back) {
    sfx::Synth s(kRate);
    s.set_engine(3000.0f, 0.5f, false);
    s.set_tires(0.8f, 0.5f);
    CHECK(rms(render(s, 0.3f)) > 0.02);

    s.set_muted(true);
    render(s, 0.3f);  // 20 ms fade
    const auto muted = render(s, 0.2f);
    bool silent = true;
    for (float x : muted) silent = silent && x == 0.0f;
    CHECK_MSG(silent, "muted output is not exact zero (rms %g)", rms(muted));

    s.set_muted(false);
    CHECK(rms(render(s, 0.3f)) > 0.02);

    s.set_suspended(true);
    render(s, 0.3f);
    const auto paused = render(s, 0.2f);
    silent = true;
    for (float x : paused) silent = silent && x == 0.0f;
    CHECK_MSG(silent, "suspended output is not exact zero (rms %g)", rms(paused));
    CHECK(!s.muted());  // suspending leaves the player's mute key alone

    s.set_suspended(false);
    CHECK(rms(render(s, 0.3f)) > 0.02);
}

TEST_CASE(audio, a_hit_while_silent_does_not_thud_on_resume) {
    sfx::Synth quiet(kRate);
    sfx::Synth hit(kRate);
    for (sfx::Synth* s : {&quiet, &hit}) {
        s->set_engine(950.0f, 0.0f, false);
        s->set_suspended(true);
        render(*s, 0.3f);
    }
    hit.trigger_impact(1.0f);
    render(hit, 0.05f);
    render(quiet, 0.05f);
    for (sfx::Synth* s : {&quiet, &hit}) s->set_suspended(false);
    CHECK(render(hit, 0.2f) == render(quiet, 0.2f));
}

TEST_CASE(audio, non_finite_and_out_of_range_inputs_stay_finite) {
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    sfx::Synth s(nan);
    CHECK_NEAR(s.sample_rate(), 48000.0f, 0.0f);
    s.set_engine(nan, nan, true, nan);
    s.set_tires(nan, inf);
    s.set_motion(-inf, nan);
    s.trigger_impact(inf);
    auto out = render(s, 0.3f);
    CHECK(all_finite_and_bounded(out));
    // NaN falls back to idle rather than poisoning the filters into silence.
    CHECK_MSG(rms(out) > 0.01, "rms %f after NaN input", rms(out));
    s.set_engine(1e9f, -5.0f, false, 7.0f);
    s.set_tires(-3.0f, 9.0f);
    s.set_motion(1e9f, -1e9f);
    s.trigger_impact(-2.0f);
    out = render(s, 0.3f);
    CHECK(all_finite_and_bounded(out));
    s.set_engine(3000.0f, 0.5f, false);
    CHECK(rms(render(s, 0.3f)) > 0.02);
}

TEST_CASE(audio, the_tyres_pan_toward_the_swinging_tail) {
    // Idle engine, loud screech: compare left/right energy with the car yawing each way.
    auto balance = [](float yaw_rate) {
        sfx::Synth s(kRate);
        s.set_engine(950.0f, 0.0f, false);
        s.set_tires(1.0f, 0.5f);
        s.set_motion(15.0f, yaw_rate);
        const auto out = render(s, 1.0f);
        const std::size_t skip = static_cast<std::size_t>(0.3f * kRate) * 2;  // settle the pan
        return rms(out, skip, 2, 0) / rms(out, skip, 2, 1);
    };
    const double left_turn = balance(2.0f);
    const double straight = balance(0.0f);
    const double right_turn = balance(-2.0f);
    CHECK_MSG(left_turn > 1.15, "L/R %f yawing left", left_turn);
    CHECK_MSG(right_turn < 1.0 / 1.15, "L/R %f yawing right", right_turn);
    CHECK_NEAR(straight, 1.0, 0.1);
}

TEST_CASE(audio, the_mix_carries_no_dc_offset) {
    // The one-sided rotor pulses average ~0.15 of full scale without the blocker; what is left
    // comes from the soft clipper bending an asymmetric wave.
    for (float rpm : {950.0f, 3000.0f, 5200.0f, 7500.0f}) {
        sfx::Synth s(kRate);
        s.set_engine(rpm, 1.0f, false, 0.8f);
        s.set_tires(0.5f, 0.5f);
        const auto out = render(s, 2.0f);
        double mean = 0.0;
        for (std::size_t i = out.size() / 4; i < out.size(); ++i) mean += out[i];
        mean /= static_cast<double>(out.size() - out.size() / 4);
        CHECK_MSG(std::abs(mean) < 0.01, "mean %f at %.0f rpm", mean, static_cast<double>(rpm));
    }
}

TEST_CASE(audio, speed_adds_road_noise_and_an_impact_adds_a_thud) {
    // Every voice draws the same noise stream whatever its level, so two renders that differ in
    // one input differ only by that voice.
    auto difference = [](float speed, float impact) {
        sfx::Synth base(kRate);
        sfx::Synth with(kRate);
        for (sfx::Synth* s : {&base, &with}) s->set_engine(950.0f, 0.0f, false);
        with.set_motion(speed, 0.0f);
        if (impact > 0.0f) with.trigger_impact(impact);
        const auto a = render(base, 0.3f);
        const auto b = render(with, 0.3f);
        double sum = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) sum += (a[i] - b[i]) * (a[i] - b[i]);
        return std::sqrt(sum / static_cast<double>(a.size()));
    };
    CHECK_MSG(difference(45.0f, 0.0f) > 0.004, "road %f", difference(45.0f, 0.0f));
    CHECK_MSG(difference(10.0f, 0.0f) < difference(45.0f, 0.0f), "road should rise with speed");
    CHECK_MSG(difference(0.0f, 1.0f) > 0.05, "thud %f", difference(0.0f, 1.0f));
    CHECK_MSG(difference(0.0f, 0.2f) < difference(0.0f, 1.0f), "a light tap is quieter");
}

TEST_CASE(audio, mono_and_surround_buffers_are_filled_and_bad_buffers_ignored) {
    sfx::Synth s(kRate);
    s.set_engine(3000.0f, 0.5f, false);
    const auto mono = render(s, 0.1f, 1);
    CHECK(all_finite_and_bounded(mono));
    CHECK(rms(mono) > 0.01);
    const auto quad = render(s, 0.1f, 4);
    CHECK(all_finite_and_bounded(quad));
    for (std::size_t i = 0; i + 3 < quad.size(); i += 4) {
        REQUIRE(quad[i + 2] == quad[i + 3]);
        REQUIRE(std::abs(quad[i + 2] - 0.5f * (quad[i] + quad[i + 1])) < 1e-6f);
    }
    float sentinel = 0.25f;
    s.render(nullptr, 64, 2);
    s.render(&sentinel, 0, 2);
    s.render(&sentinel, 1, 0);
    CHECK(sentinel == 0.25f);
}
