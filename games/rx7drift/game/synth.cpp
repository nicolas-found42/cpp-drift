#include "synth.hpp"

#include <algorithm>
#include <cmath>

namespace sfx {

namespace {

constexpr float kTwoPi = 6.28318530718f;

float one_pole(float rate, float seconds) {
    return 1.0f - std::exp(-1.0f / (rate * std::max(seconds, 1e-5f)));
}

float finite_or(float v, float fallback) { return std::isfinite(v) ? v : fallback; }
float unit(float v) { return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f; }

}  // namespace

void Svf::set(float fc, float q, float fs) {
    fc = std::clamp(fc, 10.0f, 0.45f * fs);
    const float g = std::tan(3.14159265f * fc / fs);
    k = 1.0f / std::max(q, 0.05f);
    a1 = 1.0f / (1.0f + g * (g + k));
    a2 = g * a1;
    a3 = g * a2;
}

void Svf::process(float v0, float& lp, float& bp, float& hp) {
    const float v3 = v0 - ic2;
    const float v1 = a1 * ic1 + a2 * v3;
    const float v2 = ic2 + a2 * ic1 + a3 * v3;
    ic1 = 2.0f * v1 - ic1;
    ic2 = 2.0f * v2 - ic2;
    lp = v2;
    bp = v1;
    hp = v0 - k * v1 - v2;
}

Synth::Synth(float sample_rate)
    : rate_(std::isfinite(sample_rate) ? std::clamp(sample_rate, 8000.0f, 192000.0f) : 48000.0f),
      delay_l_(kDelay, 0.0f),
      delay_r_(kDelay, 0.0f) {
    body_.set(150.0f, 1.3f, rate_);
    pipe_.set(720.0f, 2.2f, rate_);
    rasp_hp_.set(1800.0f, 0.7f, rate_);
    bov_bp_.set(3200.0f, 1.2f, rate_);
    thud_lp_.set(240.0f, 0.8f, rate_);
    road_hp_.set(1400.0f, 0.7f, rate_);
    tap_l_ = std::min<std::size_t>(kDelay - 1, static_cast<std::size_t>(0.047f * rate_));
    tap_r_ = std::min<std::size_t>(kDelay - 1, static_cast<std::size_t>(0.073f * rate_));
}

void Synth::set_engine(float rpm, float throttle, bool limiter, float boost) {
    rpm_.store(std::clamp(finite_or(rpm, 950.0f), 0.0f, 12000.0f), std::memory_order_relaxed);
    throttle_.store(unit(throttle), std::memory_order_relaxed);
    boost_in_.store(unit(boost), std::memory_order_relaxed);
    limiter_.store(limiter, std::memory_order_relaxed);
}

void Synth::set_tires(float screech, float pitch) {
    screech_.store(unit(screech), std::memory_order_relaxed);
    screech_pitch_.store(std::isfinite(pitch) ? std::clamp(pitch, 0.0f, 1.0f) : 0.5f, std::memory_order_relaxed);
}

void Synth::set_motion(float speed, float yaw_rate) {
    speed_.store(std::clamp(finite_or(std::abs(speed), 0.0f), 0.0f, 120.0f), std::memory_order_relaxed);
    yaw_rate_.store(std::clamp(finite_or(yaw_rate, 0.0f), -20.0f, 20.0f), std::memory_order_relaxed);
}

void Synth::trigger_impact(float strength) {
    impact_strength_.store(unit(strength), std::memory_order_relaxed);
    impact_seq_.fetch_add(1, std::memory_order_release);
}

float Synth::noise() {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 17;
    rng_ ^= rng_ << 5;
    return static_cast<float>(rng_ & 0xFFFFFFu) / 8388607.5f - 1.0f;
}

void Synth::render(float* out, int frames, int channels) {
    if (out == nullptr || frames <= 0 || channels <= 0) return;
    const float rpm_t = rpm_.load(std::memory_order_relaxed);
    const float thr_t = throttle_.load(std::memory_order_relaxed);
    const float boost_t = boost_in_.load(std::memory_order_relaxed);
    const bool limiter = limiter_.load(std::memory_order_relaxed);
    const float scr_t = screech_.load(std::memory_order_relaxed);
    const float pitch_t = screech_pitch_.load(std::memory_order_relaxed);
    const float speed_t = speed_.load(std::memory_order_relaxed);
    // Tyres pan toward the side the tail swings out (opposite the yaw), never fully.
    const float pan_t = std::clamp(-0.18f * yaw_rate_.load(std::memory_order_relaxed), -0.4f, 0.4f);
    const bool silent = muted_.load(std::memory_order_relaxed) || suspended_.load(std::memory_order_relaxed);
    const float gain_t = silent ? 0.0f : 0.8f;
    const std::uint32_t seq = impact_seq_.load(std::memory_order_acquire);
    if (seq != seen_impact_) {
        seen_impact_ = seq;
        thud_env_ = std::max(thud_env_, impact_strength_.load(std::memory_order_relaxed));
        thud_phase_ = 0.0f;
    }
    if (silent && gain_ == 0.0f) {
        // Already faded out: skip the DSP while paused or muted, and let a hit heard
        // during the silence go rather than thud on resume.
        thud_env_ = 0.0f;
        std::fill(out, out + static_cast<std::ptrdiff_t>(frames) * channels, 0.0f);
        return;
    }

    const float k_rpm = one_pole(rate_, 0.025f);
    const float k_thr = one_pole(rate_, 0.04f);
    const float k_scr_up = one_pole(rate_, 0.03f);
    const float k_scr_dn = one_pole(rate_, 0.12f);
    const float k_gain = one_pole(rate_, 0.02f);
    const float k_boost = one_pole(rate_, 0.015f);
    const float k_slow = one_pole(rate_, 0.08f);
    const float dt = 1.0f / rate_;
    const float pop_decay = std::exp(-dt / 0.018f);
    const float bov_decay = std::exp(-dt / 0.30f);
    const float thud_decay = std::exp(-dt / 0.22f);
    const float dc_r = 1.0f - kTwoPi * 18.0f / rate_;  // 18 Hz DC blocker

    for (int i = 0; i < frames; ++i) {
        rpm_s_ += (rpm_t - rpm_s_) * k_rpm;
        thr_s_ += (thr_t - thr_s_) * k_thr;
        scr_s_ += (scr_t - scr_s_) * (scr_t > scr_s_ ? k_scr_up : k_scr_dn);
        pitch_s_ += (pitch_t - pitch_s_) * k_scr_up;
        speed_s_ += (speed_t - speed_s_) * k_slow;
        pan_s_ += (pan_t - pan_s_) * k_slow;
        gain_ += (gain_t - gain_) * k_gain;
        if (gain_t == 0.0f && gain_ < 1e-5f) gain_ = 0.0f;  // land on exact silence

        if (--coef_counter_ <= 0) {  // modulate filter coefficients every 32 samples
            coef_counter_ = 32;
            tone_lp_.set(700.0f + 4200.0f * thr_s_ + rpm_s_ * 0.25f, 0.9f, rate_);
            pipe_.set(520.0f + rpm_s_ * 0.06f, 2.0f, rate_);
            tire_l_.set(950.0f + 950.0f * pitch_s_, 5.5f, rate_);
            tire_r_.set(985.0f + 950.0f * pitch_s_, 5.5f, rate_);
        }

        // ---- 13B two-rotor firing: one face fires per e-shaft rev per rotor ----------------
        const float fire_hz = std::max(rpm_s_, 300.0f) / 60.0f * 2.0f;
        phase_ += fire_hz * dt;
        since_fire_ += dt;
        if (phase_ >= 1.0f) {
            phase_ -= 1.0f;
            since_fire_ = 0.0f;
            rotor_ ^= 1;
            // Idle lope: uneven pulses at low rpm, smoothing out as revs rise.
            const float lope = 0.22f * (1.0f - std::clamp((rpm_s_ - 900.0f) / 2500.0f, 0.0f, 1.0f));
            pulse_amp_ = (rotor_ != 0 ? 1.0f : 0.86f) * (1.0f + lope * noise());
            // Overrun crackle: occasional unburnt-mixture pops off throttle at high rpm.
            if (thr_s_ < 0.08f && rpm_s_ > 3200.0f && noise() > 0.86f) {
                pop_env_ = 0.5f + 0.5f * std::abs(noise());
            }
        }
        const float tau = std::clamp(0.35f / fire_hz, 0.0008f, 0.006f);
        const float pulse = pulse_amp_ * std::exp(-since_fire_ / tau) *
                            (1.0f - std::exp(-since_fire_ / 0.00025f));

        float lp, bp, hp;
        float x = pulse * (0.55f + 0.45f * thr_s_);
        x += noise() * pulse * (0.18f + 0.35f * thr_s_);  // combustion rasp
        tone_lp_.process(x, lp, bp, hp);
        float engine = lp * 0.9f;
        body_.process(x, lp, bp, hp);
        engine += bp * 0.9f;
        pipe_.process(x, lp, bp, hp);
        engine += bp * (0.25f + 0.45f * thr_s_);
        rasp_hp_.process(noise() * pulse, lp, bp, hp);
        engine += hp * 0.08f * thr_s_;
        // Intake hiss (rx7-garage) and the 6th-order eccentric-shaft whine (tokyo-drift-metal).
        hiss_lp_ += (noise() - hiss_lp_) * 0.08f;
        engine += hiss_lp_ * thr_s_ * 0.18f;
        order_phase_ += 6.0f * rpm_s_ / 60.0f * dt;
        if (order_phase_ >= 1.0f) order_phase_ -= std::floor(order_phase_);
        engine += 0.045f * thr_s_ * std::sin(kTwoPi * order_phase_);

        // Pops.
        if (pop_env_ > 1e-4f) {
            engine += noise() * pop_env_ * 0.9f;
            pop_env_ *= pop_decay;
        }
        // Rev limiter: hard ignition cut at ~16 Hz.
        if (limiter) {
            limiter_phase_ += 16.0f * dt;
            if (limiter_phase_ >= 1.0f) limiter_phase_ -= 1.0f;
            if (limiter_phase_ < 0.45f) engine *= 0.15f;
        }
        engine *= 0.55f + 0.25f * std::clamp(rpm_s_ / 8000.0f, 0.0f, 1.0f);

        // ---- sequential twin-turbo whistle + blow-off valve (driven by physical boost) ----
        boost_ += (boost_t - boost_) * k_boost;
        boost_peak_ = std::max(boost_, boost_peak_ * (1.0f - dt * 1.8f));
        whine_phase_ += (1800.0f + rpm_s_ * 0.55f + boost_ * 900.0f) * dt;
        if (whine_phase_ >= 1.0f) whine_phase_ -= std::floor(whine_phase_);
        float turbo = std::sin(kTwoPi * whine_phase_) * 0.028f * boost_;
        if ((boost_peak_ - boost_ > 0.16f && boost_peak_ > 0.32f && thr_s_ < 0.30f) ||
            (prev_thr_ > 0.55f && thr_s_ < 0.25f && boost_ > 0.30f)) {
            bov_env_ = std::max(bov_env_, boost_peak_);
            boost_peak_ = boost_;
        }
        prev_thr_ = thr_s_;
        if (bov_env_ > 1e-4f) {
            bov_bp_.process(noise(), lp, bp, hp);
            turbo += bp * bov_env_ * 0.35f;
            bov_env_ *= bov_decay;
        }

        // ---- road noise: high-passed hiss rising with speed (tokyo-drift) -----------------
        road_hp_.process(noise(), lp, bp, hp);
        const float road = hp * std::min(speed_s_ / 45.0f, 1.0f) * 0.025f;

        // ---- tyre screech: two decorrelated resonant bands + squeal tone with vibrato ----
        float tire_l = 0.0f;
        float tire_r = 0.0f;
        if (scr_s_ > 1e-4f) {
            float bl, br;
            tire_l_.process(noise(), lp, bl, hp);
            tire_r_.process(noise(), lp, br, hp);
            vib_phase_ += 6.5f * dt;
            if (vib_phase_ >= 1.0f) vib_phase_ -= 1.0f;
            const float f = (760.0f + 520.0f * pitch_s_) * (1.0f + 0.018f * std::sin(kTwoPi * vib_phase_));
            squeal_phase_ += f * dt;
            if (squeal_phase_ >= 1.0f) squeal_phase_ -= std::floor(squeal_phase_);
            const float squeal = std::sin(kTwoPi * squeal_phase_) + 0.3f * std::sin(2.0f * kTwoPi * squeal_phase_);
            const float level = scr_s_ * scr_s_ * 0.55f;
            tire_l = (bl * 1.6f + squeal * 0.16f) * level * std::sqrt(0.5f * (1.0f - pan_s_)) * 1.41421356f;
            tire_r = (br * 1.6f + squeal * 0.16f) * level * std::sqrt(0.5f * (1.0f + pan_s_)) * 1.41421356f;
        }

        // ---- impact thud: harder hits ring higher (drift-game: 42 + 78 * env Hz) ----------
        float thud = 0.0f;
        if (thud_env_ > 1e-4f) {
            thud_phase_ += (42.0f + 78.0f * thud_env_) * dt;
            if (thud_phase_ >= 1.0f) thud_phase_ -= std::floor(thud_phase_);
            thud_lp_.process(noise(), lp, bp, hp);
            thud = (std::sin(kTwoPi * thud_phase_) * 0.8f + lp * 1.5f) * thud_env_;
            thud_env_ *= thud_decay;
        }

        const float centre = engine * 1.1f + turbo + thud + road;
        float dry[2] = {centre + tire_l, centre + tire_r};
        // Garage echo, cross-fed so each side hears the other wall.
        const std::size_t rl = (delay_pos_ + kDelay - tap_l_) % kDelay;
        const std::size_t rr = (delay_pos_ + kDelay - tap_r_) % kDelay;
        const float echo_l = delay_r_[rl];
        const float echo_r = delay_l_[rr];
        delay_l_[delay_pos_] = dry[0] + 0.12f * echo_l;
        delay_r_[delay_pos_] = dry[1] + 0.12f * echo_r;
        delay_pos_ = (delay_pos_ + 1) % kDelay;
        dry[0] += 0.22f * echo_l;
        dry[1] += 0.22f * echo_r;

        float wet[2];
        for (std::size_t c = 0; c < 2; ++c) {
            const float y = dry[c] - dc_x_[c] + dc_r * dc_y_[c];
            dc_x_[c] = dry[c];
            dc_y_[c] = std::isfinite(y) ? y : 0.0f;
            wet[c] = std::tanh(dc_y_[c] * 1.3f) * 0.75f * gain_;
        }
        if (channels == 1) {
            out[i] = 0.5f * (wet[0] + wet[1]);
        } else {
            out[i * channels] = wet[0];
            out[i * channels + 1] = wet[1];
            for (int c = 2; c < channels; ++c) out[i * channels + c] = 0.5f * (wet[0] + wet[1]);
        }
    }
}

}  // namespace sfx
