#include "audio.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace sfx {

namespace {
constexpr float kTwoPi = 6.28318530718f;

float one_pole(float rate, float seconds) {
    return 1.0f - std::exp(-1.0f / (rate * std::max(seconds, 1e-5f)));
}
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

bool EngineAudio::open() {
    SDL_AudioSpec want{};
    SDL_AudioSpec have{};
    want.freq = 48000;
    want.format = AUDIO_F32SYS;
    want.channels = 2;
    want.samples = 512;
    want.callback = &EngineAudio::callback;
    want.userdata = this;
    device_ = SDL_OpenAudioDevice(nullptr, 0, &want, &have,
                                  SDL_AUDIO_ALLOW_FREQUENCY_CHANGE | SDL_AUDIO_ALLOW_SAMPLES_CHANGE);
    if (device_ == 0) {
        std::fprintf(stderr, "audio: SDL_OpenAudioDevice failed: %s (continuing silently)\n",
                     SDL_GetError());
        return false;
    }
    rate_ = static_cast<float>(have.freq);
    channels_ = have.channels;
    body_.set(150.0f, 1.3f, rate_);
    pipe_.set(720.0f, 2.2f, rate_);
    rasp_hp_.set(1800.0f, 0.7f, rate_);
    bov_bp_.set(3200.0f, 1.2f, rate_);
    thud_lp_.set(240.0f, 0.8f, rate_);
    SDL_PauseAudioDevice(device_, 0);
    return true;
}

void EngineAudio::close() {
    if (device_ != 0) {
        SDL_CloseAudioDevice(device_);
        device_ = 0;
    }
}

void EngineAudio::set_engine(float rpm, float throttle, bool limiter, float boost) {
    rpm_.store(std::isfinite(rpm) ? rpm : 950.0f, std::memory_order_relaxed);
    throttle_.store(std::clamp(throttle, 0.0f, 1.0f), std::memory_order_relaxed);
    boost_in_.store(std::isfinite(boost) ? std::clamp(boost, 0.0f, 1.0f) : 0.0f,
                    std::memory_order_relaxed);
    limiter_.store(limiter, std::memory_order_relaxed);
}

void EngineAudio::set_tires(float screech, float pitch) {
    screech_.store(std::clamp(screech, 0.0f, 1.0f), std::memory_order_relaxed);
    screech_pitch_.store(std::clamp(pitch, 0.0f, 1.0f), std::memory_order_relaxed);
}

void EngineAudio::trigger_impact(float strength) {
    impact_strength_.store(std::clamp(strength, 0.0f, 1.0f), std::memory_order_relaxed);
    impact_seq_.fetch_add(1, std::memory_order_release);
}

float EngineAudio::noise() {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 17;
    rng_ ^= rng_ << 5;
    return static_cast<float>(rng_ & 0xFFFFFFu) / 8388607.5f - 1.0f;
}

void SDLCALL EngineAudio::callback(void* user, Uint8* stream, int len) {
    auto* self = static_cast<EngineAudio*>(user);
    const int frames = len / static_cast<int>(sizeof(float)) / self->channels_;
    self->render(reinterpret_cast<float*>(stream), frames);
}

void EngineAudio::render(float* out, int frames) {
    const float rpm_t = rpm_.load(std::memory_order_relaxed);
    const float thr_t = throttle_.load(std::memory_order_relaxed);
    const float boost_t = boost_in_.load(std::memory_order_relaxed);
    const bool limiter = limiter_.load(std::memory_order_relaxed);
    const float scr_t = screech_.load(std::memory_order_relaxed);
    const float pitch_t = screech_pitch_.load(std::memory_order_relaxed);
    const float gain_t = muted_.load(std::memory_order_relaxed) ? 0.0f : 0.8f;
    const std::uint32_t seq = impact_seq_.load(std::memory_order_acquire);
    if (seq != seen_impact_) {
        seen_impact_ = seq;
        thud_env_ = std::max(thud_env_, impact_strength_.load(std::memory_order_relaxed));
        thud_phase_ = 0.0f;
    }

    const float k_rpm = one_pole(rate_, 0.025f);
    const float k_thr = one_pole(rate_, 0.04f);
    const float k_scr_up = one_pole(rate_, 0.03f);
    const float k_scr_dn = one_pole(rate_, 0.12f);
    const float k_gain = one_pole(rate_, 0.02f);
    const float k_boost = one_pole(rate_, 0.015f);
    const float dt = 1.0f / rate_;
    const float pop_decay = std::exp(-dt / 0.018f);
    const float bov_decay = std::exp(-dt / 0.30f);
    const float thud_decay = std::exp(-dt / 0.22f);

    for (int i = 0; i < frames; ++i) {
        rpm_s_ += (rpm_t - rpm_s_) * k_rpm;
        thr_s_ += (thr_t - thr_s_) * k_thr;
        scr_s_ += (scr_t - scr_s_) * (scr_t > scr_s_ ? k_scr_up : k_scr_dn);
        pitch_s_ += (pitch_t - pitch_s_) * k_scr_up;
        gain_ += (gain_t - gain_) * k_gain;

        if (--coef_counter_ <= 0) {  // modulate filter coefficients every 32 samples
            coef_counter_ = 32;
            tone_lp_.set(700.0f + 4200.0f * thr_s_ + rpm_s_ * 0.25f, 0.9f, rate_);
            pipe_.set(520.0f + rpm_s_ * 0.06f, 2.0f, rate_);
            tire_bp_.set(950.0f + 950.0f * pitch_s_, 5.5f, rate_);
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

        // ---- tyre screech: resonant noise band + squeal tone with vibrato ----------------
        float tires = 0.0f;
        if (scr_s_ > 1e-4f) {
            tire_bp_.process(noise(), lp, bp, hp);
            vib_phase_ += 6.5f * dt;
            if (vib_phase_ >= 1.0f) vib_phase_ -= 1.0f;
            const float f = (760.0f + 520.0f * pitch_s_) * (1.0f + 0.018f * std::sin(kTwoPi * vib_phase_));
            squeal_phase_ += f * dt;
            if (squeal_phase_ >= 1.0f) squeal_phase_ -= std::floor(squeal_phase_);
            const float squeal = std::sin(kTwoPi * squeal_phase_) + 0.3f * std::sin(2.0f * kTwoPi * squeal_phase_);
            tires = (bp * 1.6f + squeal * 0.16f) * scr_s_ * scr_s_ * 0.55f;
        }

        // ---- impact thud ------------------------------------------------------------------
        float thud = 0.0f;
        if (thud_env_ > 1e-4f) {
            thud_phase_ += 52.0f * dt;
            thud_lp_.process(noise(), lp, bp, hp);
            thud = (std::sin(kTwoPi * thud_phase_) * 0.8f + lp * 1.5f) * thud_env_;
            thud_env_ *= thud_decay;
        }

        float mix = engine * 1.1f + turbo + tires + thud;
        mix = std::tanh(mix * 1.3f) * 0.75f * gain_;
        for (int c = 0; c < channels_; ++c) out[i * channels_ + c] = mix;
    }
}

}  // namespace sfx
